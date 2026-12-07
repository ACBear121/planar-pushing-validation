"""Exploratory support-friction checks using only A calibration and E familiar actions."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from scipy.signal import savgol_filter
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
MASS, G = .8374, 9.81


def rows_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def write_csv(path, rows):
    with path.open("w", newline="") as file:
        writer=csv.DictWriter(file,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def positions(record, straight):
    channels = {}
    for key in ("object_pose", "tip_pose", "ft_wrench"):
        x = np.asarray(record[key])
        _, ix = np.unique(x[:,0],return_index=True)
        channels[key] = x[ix].copy()
    ob=channels["object_pose"]
    ob[:,3] = np.unwrap(ob[:,3])
    lo=max(x[0,0] for x in channels.values())
    hi=min(x[-1,0] for x in channels.values())
    times=np.arange(0.,hi-lo,.004)
    def align(key,n):
        native=channels[key]
        return np.stack([np.interp(times,native[:,0]-lo,native[:,j]) for j in range(1,n+1)],axis=1)
    ob=align("object_pose",3)
    start=np.median(ob[:5],axis=0)
    out={"acquisition_utc_s":lo,"x_mm":start[0]*1000,"y_mm":start[1]*1000,"yaw0_rad":start[2]}
    if not straight:
        return out
    tip=align("tip_pose",2)
    force=align("ft_wrench",2)
    delta=tip[-1]-tip[0]
    unit=delta/np.linalg.norm(delta)
    lateral=np.array([-unit[1],unit[0]])
    progress=(tip-tip[0])@delta/(delta@delta)
    def derivative(x,n=1):
        return savgol_filter(x,11,2,deriv=n,delta=.004,axis=0)
    vt,vo=derivative(tip),derivative(ob)
    a=derivative(ob[:,:2],2)
    speed_tip = np.linalg.norm(vt,axis=1)*1000
    speed_ob = np.linalg.norm(vo[:,:2],axis=1)*1000
    mask=(progress>=.25)&(progress<=.75)&(speed_tip>=15)&(speed_tip<=25)&(speed_ob>=5)
    mask[:5]=False
    mask[-5:]=False
    out["frames"]=int(mask.sum())
    if out["frames"]<10:
        return out
    drive=-(force[mask]@unit)
    accel=a[mask]@unit
    proxy=drive/(MASS*G)
    corrected=proxy-accel/G
    out.update(mu_contact=np.median(proxy),mu_inertial=np.median(corrected),drive_N=np.median(drive),
               abs_cross_N=np.median(np.abs(force[mask]@lateral)),object_speed_mm_s=np.median(speed_ob[mask]),
               tip_speed_mm_s=np.median(speed_tip[mask]),object_accel_along_m_s2=np.median(accel),
               median_abs_object_accel_m_s2=np.median(np.abs(accel)),
               tip_accel_along_m_s2=np.median(derivative(tip,2)[mask]@unit),
               abs_object_turn_deg=abs(np.rad2deg(ob[-1,2]-ob[0,2])),
               spatial_x_mid_mm=np.median(ob[mask,0])*1000,spatial_y_mid_mm=np.median(ob[mask,1])*1000)
    return out


def bounds(values):
    return [float(v) for v in np.quantile(values,[0,.1,.5,.9,1])]


def fits(data,targets):
    group=np.array([r["action"] for r in data])
    groups=sorted(set(group))
    group_id=np.stack([group==g for g in groups],axis=1).astype(float)
    fold=np.zeros(len(data),dtype=int)
    ordinal=np.zeros(len(data))
    for g in groups:
        idx=np.flatnonzero(group==g)
        idx=idx[np.argsort([data[k]["acquisition_utc_s"] for k in idx])]
        ordinal[idx]=np.arange(len(idx))/max(1,len(idx)-1)
        for i,chunk in enumerate(np.array_split(idx,5)):
            fold[chunk]=i
    theta=np.array([r["yaw0_rad"] for r in data])
    base=np.stack([ordinal,np.sin(2*theta),np.cos(2*theta)],axis=1)
    space=np.array([[r["x_mm"],r["y_mm"]] for r in data])
    out=[]
    for target in targets:
        y=np.array([r[target] for r in data])
        for kind,pre in (("action_order_heading",base),("plus_xy",np.column_stack((base,space)))):
            trainpred=np.empty(len(y))
            cvpred=np.empty(len(y))
            for hold in [-1,0,1,2,3,4]:
                train=fold!=hold
                test=np.ones(len(y),dtype=bool) if hold==-1 else ~train
                sd=pre[train].std(axis=0)
                x=np.column_stack((group_id,(pre-pre[train].mean(axis=0))/np.where(sd>1e-8,sd,1)))
                pred=x[test]@np.linalg.lstsq(x[train],y[train],rcond=None)[0]
                (trainpred if hold==-1 else cvpred)[test]=pred
            out.append(dict(target=target,model=kind,n=len(data),R2_all=1-((y-trainpred)**2).sum()/((y-y.mean())**2).sum(),
                            five_fold_blocked_RMSE=np.sqrt(np.mean((y-cvpred)**2))))
    return out


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace",type=Path,required=True)
    parser.add_argument("--results",type=Path,default=HERE/"results")
    args=parser.parse_args()
    output=args.results/"surface"
    output.mkdir(exist_ok=True,parents=True)
    selected=[r for r in rows_csv(args.workspace/"ingest/trials.csv") if r["split"] in ("A","E")]
    evaluated={r["file"]:r for r in rows_csv(args.results/"scores_E.csv") if r["variant"]=="box" and r["arm"]=="deploy"}
    A, E=[],[]
    for row in selected:
        a, t = float(row["s"]),float(row["t_rad"])
        new=dict(file=row["filename"],s=a,t_rad=t,action=f"{a}/{t}",rep=int(row["rep"]))
        new.update(positions(json.loads((args.workspace/"raw"/row["filename"]).read_bytes()),row["split"]=="A"))
        if row["split"]=="E":
            e=evaluated[new["file"]]
            yaw=float(e["sim_yaw_deg"])-float(e["real_yaw_deg"])
            new.update(yaw_residual_deg=(yaw+180)%360-180,lateral_residual_mm=float(e["sim_lateral_mm"])-float(e["real_lateral_mm"]),
                       endpoint_loss=float(e["lateral_yaw_loss"]))
            E.append(new)
        else:
            A.append(new)
    write_csv(output/"A_proxy.csv",A); write_csv(output/"E_known_patch.csv",E)
    valid = [r for r in A if "mu_inertial" in r]
    if not valid:
        raise ValueError("No centered trial met the fixed quasi-steady criterion.")
    regressions=fits(valid,["mu_inertial"])+fits(E,["yaw_residual_deg","lateral_residual_mm","endpoint_loss"])
    write_csv(output/"blocked_regression.csv",regressions)
    summary={"A_used":len(valid),"A_available":len(A),"E_available":len(E),"quantile_order":[0,.1,.5,.9,1],
             "A_proxy_quantiles":{k:bounds([r[k] for r in valid]) for k in
                ("mu_contact","mu_inertial","drive_N","abs_cross_N","tip_speed_mm_s","object_speed_mm_s",
                 "object_accel_along_m_s2","median_abs_object_accel_m_s2","tip_accel_along_m_s2","abs_object_turn_deg","frames")},
             "A_proxy_inertial_change_quantiles":bounds([r["mu_inertial"]-r["mu_contact"] for r in valid]),
             "A_spearman_unadjusted":{k:float(spearmanr([r["mu_inertial"] for r in valid],[r[k] for r in valid]).statistic)
                                       for k in ("x_mm","y_mm","acquisition_utc_s","tip_accel_along_m_s2")},
             "A_x_y_order_spearman":{k:float(spearmanr([r[k] for r in valid],[r["acquisition_utc_s"] for r in valid]).statistic) for k in ("x_mm","y_mm")}}
    xyA=np.array([[r["x_mm"],r["y_mm"]] for r in A])
    xyE=np.array([[r["x_mm"],r["y_mm"]] for r in E])
    acts=np.array([r["action"] for r in E]); same=acts[:,None]==acts[None,:]
    diff=cdist(xyE,xyE);np.fill_diagonal(diff,np.inf)
    nearest={"E_other_action":np.where(same,np.inf,diff).min(axis=1),
             "E_same_action":np.where(same,diff,np.inf).min(axis=1),"E_to_A":cdist(xyE,xyA).min(axis=1)}
    summary["nearest_mm"]={k:{"quantiles":bounds(v),"within_5_10_20_mm":[int(sum(v<=b)) for b in (5,10,20)]} for k,v in nearest.items()}
    for label,xy in [("A",xyA),("E",xyE)]:
        summary[label+"_initial_center_mm"]={"min_xy":xy.min(axis=0).tolist(),"max_xy":xy.max(axis=0).tolist(),
            "within_authors_nominal_robot_scan_rectangle":int(np.sum((xy[:,0]>=250)&(xy[:,0]<=450)&(xy[:,1]>=-233)&(xy[:,1]<=197)))}
    (output/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    print(output,len(A),len(valid),len(E))


if __name__=="__main__":
    main()

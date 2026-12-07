"""Exploratory, E-only input/geometry checks. Generates no model or new arm.

The whole-condition split C and the final lockbox D are never read. Contact
features after motion starts share the measured square signal with the response
and must not be interpreted as causal predictors.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from friction import contiguous, geometry, prep, project
from simrun import InvalidSignal, load_record, placement, score, wrap

HALF_SIDE = .045
FEATURES = ["initial_x_mm","initial_y_mm","yaw_about_within_action_mean_deg","initial_s", 
            "initial_gap_mm","early_s","early_gap_mm","straightness_max_mm","tip_travel_mm","command_angle_error_deg","rep"]
ENDPOINTS = ["signed_lateral_error_mm","signed_turn_error_deg"]
METHOD = """E only: same eight previously seen s,t action cells, all eligible new repetitions.
Initial pose = median first 20ms in the common interval. Initial gap is a signed,
geometric rod-surface clearance; it is not force-confirmed contact. Side 0 is
the local square +Y face; s=(45mm-x_local)/90mm. Early geometry uses the first
six consecutive 4ms samples (first to last span 20ms) of the first eligible single-face interval (good native
time support, 11-point Savitzky–Golay, tip speed >=5mm/s, compressive reaction
>=0.5N, |geometric gap|<=1.5mm, >=5mm from corners). Straightness is maximum
perpendicular deviation of the aligned 11-ms smoothed pusher positions from
the line between the two recorded endpoints. Net tip angle is expressed relative
to the initial inward normal with the sign convention of the nominal push.
Position in robot frame.
Correlations are Spearman ranks within each discrete action, with descriptive
action-equal means. Yaw is centered about circular mean within each action.
Residual is model minus measurement. Endpoint residuals share measurements with
early gap/s. Trial order, plate coordinates, orientation, load, and alignment
may covary. No significance testing, selection of effects or model tuning.
"""


def extract(row, path):
    t,valid,tip,obj,f=pre=prep(path)
    g=geometry(pre,11)
    r,qc=load_record(path)
    sc=score(r,placement(r["ob"]),"box",.25,.25)
    initial=np.median(obj[t<.020],axis=0)
    d=np.median(tip[t<.020,:2],axis=0)-initial[:2]
    c,s=np.cos(initial[2]),np.sin(initial[2])
    local=d @ np.array([[c,-s],[s,c]])
    # A reliable contact window uses external force and geometry. No criterion
    # consults rollouts or fit residuals. lateral coordinate increases with s.
    qualifying=(g['good']&(g['side']==1)&(g['pusher_speed']>=5)&
                (project(g['force'],g['n'])>=.5)&(np.abs(g['gap'])<=.0015)&
                (np.abs(g['local_t'])<=.04))
    eligible=np.flatnonzero(contiguous(qualifying.astype(int),6))
    early=eligible[:6]
    drift=r['tip'][-1]-r['tip'][0];dist=np.linalg.norm(drift)
    local_travel=drift @ np.array([[c,-s],[s,c]])
    command_angle_error=np.rad2deg(wrap(np.arctan2(local_travel[0],-local_travel[1])-float(row["t_rad"])))
    sdev=(r['tip']-r['tip'][0]) @ np.array([-drift[1],drift[0]]) / dist
    output=dict(file=path.name,s=float(row['s']),t_rad=float(row['t_rad']),rep=int(row['rep']),
          initial_x_mm=1000*initial[0],initial_y_mm=1000*initial[1],initial_yaw_deg=np.rad2deg(wrap(initial[2])),
          initial_s=(HALF_SIDE-local[0])/(2*HALF_SIDE),initial_gap_mm=1000*(local[1]-HALF_SIDE-.00475),
          early_s=(.5+np.median(g['local_t'][early])/(2*HALF_SIDE)) if len(early) else np.nan,
          early_gap_mm=1000*np.median(g['gap'][early]) if len(early) else np.nan,
          early_time_s=t[early[0]] if len(early) else np.nan,
          early_ok=bool(len(early)),straightness_max_mm=np.max(abs(sdev))*1000,
          tip_travel_mm=dist*1000,command_angle_error_deg=command_angle_error,signed_lateral_error_mm=sc['sim_lateral_mm']-sc['real_lateral_mm'],
          signed_turn_error_deg=np.rad2deg(wrap(np.deg2rad(sc['sim_yaw_deg']-sc['real_yaw_deg']))),
          initial_edge_ok=abs(local[0])<=.045 and local[1]>.04)
    return output


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,required=True,help='Per-file transport manifest from fetch_data.py')
    parser.add_argument('--raw-dir',type=Path,required=True)
    parser.add_argument('--out',type=Path,default=Path(__file__).parent/'results'/'known_geometry')
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    with args.manifest.open(newline='') as f:
        rows=[r for r in csv.DictReader(f) if r['split']=='E']
    assert len(rows)==776 and len({(r['s'],r['t_rad']) for r in rows})==8
    results=[]; exclusions=[]
    for row in rows:
        try:
            results.append(extract(row,args.raw_dir/row['filename']))
        except InvalidSignal as e:
            exclusions.append(dict(file=row['filename'],reason=str(e)))
    frame=pd.DataFrame(results)
    for (s,t),group in frame.groupby(['s','t_rad']):
        angle=np.deg2rad(group.initial_yaw_deg.to_numpy()); mean=np.arctan2(np.sin(angle).mean(),np.cos(angle).mean())
        frame.loc[group.index,'yaw_about_within_action_mean_deg']=np.rad2deg(wrap(angle-mean))
    frame.to_csv(args.out/'trials_E_geometry.csv',index=False)
    corrs=[];summ=[]
    for (s,t),group in frame.groupby(['s','t_rad']):
        for x in FEATURES:
            v=group[x].dropna()
            summ.append(dict(s=s,t_rad=t,quantity=x,n=len(v),mean=v.mean(),SD=v.std(),
                             p05=v.quantile(.05),p50=v.median(),p95=v.quantile(.95)))
            for y in ENDPOINTS:
                xy=group[[x,y]].dropna()
                if len(xy)>=10 and xy[x].nunique()>1 and xy[y].nunique()>1:
                    a,b=rankdata(xy[x]),rankdata(xy[y])
                    rho=np.corrcoef(a,b)[0,1]
                else:
                    rho=np.nan
                corrs.append(dict(s=s,t_rad=t,feature=x,residual=y,n=len(xy),rho=rho))
    correlations=pd.DataFrame(corrs)
    correlations.to_csv(args.out/'per_action_rank_correlations.csv',index=False)
    correlations.groupby(['feature','residual']).rho.agg(['count','mean','min','max']).to_csv(
        args.out/'across_action_rank_summary.csv')
    pd.DataFrame(summ).to_csv(args.out/'per_action_input_distributions.csv',index=False)
    pd.DataFrame(exclusions,columns=['file','reason']).to_csv(args.out/'exclusions.csv',index=False)
    (args.out/'method.txt').write_text(METHOD)


if __name__=='__main__':
    main()

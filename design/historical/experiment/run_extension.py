"""One-parameter fit on new actions, frozen independent scoring and retrospective checks.

Run train before evaluate; training never opens a fresh-test or old evaluation trace.
Use the unchanged original pilot.py and verify.py from the 11/29 study.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import sys
import numpy as np
import mujoco

HERE = Path(__file__).resolve().parent
PATTERN = re.compile(r'_s=([-\d.]+)_t=([-\d.]+)_rep=(\d+)\.json')
BASE = .25
METRICS = ['force_vec_rmse_N', 'endpoint_position_mm', 'endpoint_angle_deg']
PLACEMENT_METRICS = ['lateral_yaw_loss', 'lateral_mae_mm', 'yaw_mae_deg']
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def trial_id(p):
    m = PATTERN.search(p.name)
    if m is None:
        raise ValueError(f'Cannot parse trial name: {p.name}')
    return float(m[1]), float(m[2]), int(m[3])
def wrapped_degrees(v):
    vr = np.deg2rad(v)
    return np.rad2deg(np.arctan2(np.sin(vr),np.cos(vr)))
def placement(arr):
    arr = arr.copy()
    arr[:,2] = np.unwrap(arr[:,2])
    start=np.median(arr[:10], axis=0)
    end=np.median(arr[-10:], axis=0)
    dx,dy=(end[:2]-start[:2])*1000
    a=start[2]
    return np.array([np.sin(a)*dx-np.cos(a)*dy, np.cos(a)*dx+np.sin(a)*dy, wrapped_degrees(np.rad2deg(end[2]-a))])
def placement_loss(sim,real):
    lateral = sim[1]-real[1]
    yaw = wrapped_degrees(sim[2]-real[2])
    return (lateral/2)**2 + (yaw/3)**2, abs(lateral), abs(yaw)
def set_tip(pilot,original,mu):
    token='friction=".25 .25 .005'
    assert original.count(token)==1
    pilot.SCENE = original.replace(token, f'friction="{mu:.6f} {mu:.6f} .005')
def write_csv(p,rows):
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
def read_group(folder,expected,source,omit=()):
    paths=sorted(folder.glob('motion*.json'))
    unique={p.name for p in paths}
    assert len(unique)==len(paths)
    if omit:
        paths=[p for p in paths if trial_id(p)[:2] not in omit]
    pairs={trial_id(p)[:2] for p in paths}
    assert len(paths)==expected,(folder,len(paths),expected)
    return [(p,source.trial(p)) for p in paths],pairs
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['train','evaluate','sensitivity'])
    parser.add_argument('--original', type=Path, required=True)
    parser.add_argument('--previous-data', type=Path, required=True)
    parser.add_argument('--train-data', type=Path, default=HERE/'new-train')
    parser.add_argument('--fresh-data', type=Path, default=HERE/'new-fresh')
    args=parser.parse_args()
    sys.path.insert(0,str(args.original.resolve()))
    import pilot
    from verify import accepted
    assert mujoco.__version__=='3.3.7'
    scene=pilot.SCENE
    design_path=HERE/'design.json'
    design=json.loads(design_path.read_text())
    old_actions={(float(r['s']),float(r['t'])) for r in json.loads((args.original/'verification.json').read_text())}
    assert len(old_actions)==8
    if args.stage=='train':
        experiments,actions=read_group(args.train_data,12,pilot)
        assert not actions & (old_actions|{(.5,0)})
        losses=[]
        for mu in np.arange(1,21)/20:
            set_tip(pilot,scene,mu)
            errs=[]
            for path,rec in experiments:
                s,t,rep=trial_id(path)
                value=placement_loss(placement(pilot.rollout(rec,BASE,True)), placement(rec['ob']))
                errs.append(dict(file=path.name,s=s,t_rad=t,rep=rep,tip_mu=mu,**dict(zip(PLACEMENT_METRICS,value,strict=True))))
            losses.extend(errs)
        write_csv(HERE/'new_fit_trials.csv',losses)
        curve=[dict(tip_mu=mu,**{k:float(np.mean([r[k] for r in losses if r['tip_mu']==mu])) for k in PLACEMENT_METRICS}) for mu in np.arange(1,21)/20]
        best=min(r['lateral_yaw_loss'] for r in curve)
        chosen=min([r['tip_mu'] for r in curve if abs(r['lateral_yaw_loss']-best)<=1e-12],key=lambda mu:(abs(mu-BASE),mu))
        write_csv(HERE/'new_fit_grid.csv',curve)
        frozen=dict(tip_mu=chosen,floor_mu=BASE,fit_loss=best,baseline_loss=next(r['lateral_yaw_loss'] for r in curve if r['tip_mu']==BASE),design_sha256=sha(design_path),training_grid_sha256=sha(HERE/'new_fit_grid.csv'),model_sha256=sha(args.original/'pilot.py'),training_files={p.name:sha(p) for p,_ in experiments})
        out=HERE/'frozen_fit.json'
        if out.exists():
            assert json.loads(out.read_text())==frozen
        else:
            out.write_text(json.dumps(frozen,indent=2))
        print({k:v for k,v in frozen.items() if k!='training_files'})
        return
    if args.stage=='evaluate':
        frozen=json.loads((HERE/'frozen_fit.json').read_text())
        assert sha(design_path)==frozen['design_sha256']
        assert sha(args.original/'pilot.py')==frozen['model_sha256']
        groups={'previous_24': read_group(args.previous_data,24,pilot,{(.5,0)}), 'fresh_12':read_group(args.fresh_data,12,pilot)}
        train_ids={trial_id(Path(p))[:2] for p in frozen['training_files']}
        assert groups['previous_24'][1]==old_actions
        assert len(groups['fresh_12'][1])==4
        assert not groups['fresh_12'][1] & (old_actions|train_ids|{(.5,0)})
        coefficients=sorted({BASE,frozen['tip_mu']})
    else:
        groups={'previous_24':read_group(args.previous_data,24,pilot,{(.5,0)})}
        coefficients=[.10,BASE,.50]
    oldrows={r['file']:r for r in json.loads((args.original/'verification.json').read_text()) if r['mu']==BASE}
    results=[]
    summary=[]
    for group,(experiments,actions) in groups.items():
        for mu in coefficients:
            set_tip(pilot,scene,mu)
            subset=[]
            for path,rec in experiments:
                simpose=pilot.rollout(rec,BASE,True)
                simpose[:,2]=np.unwrap(simpose[:,2])
                obs=placement(rec['ob'])
                pred=placement(simpose)
                calc=pilot.rollout(rec,BASE)
                real=bool(accepted(rec['ob']))
                sim=bool(accepted(simpose))
                code=('TP' if real else 'FP') if sim else ('FN' if real else 'TN')
                s,t,rep=trial_id(path)
                row=dict(group=group,file=path.name,s=s,t_rad=t,rep=rep,tip_mu=mu,floor_mu=BASE,real_pass=real,sim_pass=sim,label=code)
                for prefix, vals in [('real',obs),('sim',pred)]:
                    row.update({f'{prefix}_{k}':float(v) for k,v in zip(['advance_mm','lateral_mm','yaw_deg'],vals,strict=True)})
                row.update(dict(zip(PLACEMENT_METRICS,placement_loss(pred,obs),strict=True)))
                row.update(calc)
                if group=='previous_24' and mu==BASE:
                    expected=oldrows[path.name]
                    assert row['real_pass']==expected['real_pass'] and row['sim_pass']==expected['sim_pass']
                    for k in METRICS: assert abs(row[k]-expected[k])<1e-10
                subset.append(row)
            totals=dict(group=group,tip_mu=mu,n=len(subset),**{code:sum(r['label']==code for r in subset) for code in ('TP','FP','FN','TN')})
            for k in METRICS+PLACEMENT_METRICS: totals[k]=float(np.mean([r[k] for r in subset]))
            summary.append(totals)
            results.extend(subset)
    print(json.dumps(summary,indent=2))
    write_csv(HERE/(args.stage+'_summary.csv'),summary)
    write_csv(HERE/(args.stage+'_trials.csv'),results)
if __name__=='__main__':main()

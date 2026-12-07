"""Finite two-point pusher-friction sensitivity on the A/B calibration actions.

A uses fresh native replays. B reuses the identically configured frozen B-fit
rows. This supplement does not train a coefficient or use C/D outcomes.
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from simrun import ROOT, load_record, placement, schedule, score, sha, write_csv, write_json

FLOOR = 0.25
TIPS = (0.25, 0.50)
FIELDS = ('sim_lateral_mm','sim_yaw_deg','force_vec_rmse_N')
METRICS = ('lateral_change_mm','abs_lateral_change_mm','yaw_change_deg',
           'abs_yaw_change_deg','force_rmse_change_N','abs_force_rmse_change_N')


def pass_value(value):
    if value in ('True',True):
        return True
    if value in ('False',False):
        return False
    raise ValueError(f'Cannot parse pass label {value!r}')


def paired(row, low, high):
    delta_lateral=float(high['sim_lateral_mm'])-float(low['sim_lateral_mm'])
    delta_yaw=float(high['sim_yaw_deg'])-float(low['sim_yaw_deg'])
    delta_yaw=float(np.rad2deg(np.arctan2(np.sin(np.deg2rad(delta_yaw)),np.cos(np.deg2rad(delta_yaw)))))
    delta_force=float(high['force_vec_rmse_N'])-float(low['force_vec_rmse_N'])
    out={field:row[field] for field in ('split','file','s','t_rad','rep')}
    for name,scored in (('025',low),('050',high)):
        out.update({f'{field}_{name}':float(scored[field]) for field in FIELDS})
        out[f'sim_pass_{name}']=pass_value(scored['sim_pass'])
    out.update(dict(zip(METRICS,(delta_lateral,abs(delta_lateral),delta_yaw,abs(delta_yaw),
                                delta_force,abs(delta_force)),strict=True)))
    out['pass_changed']=out['sim_pass_025']!=out['sim_pass_050']
    return out


def packed_rows(path, arms):
    records=defaultdict(dict)
    with path.open(newline='') as stream:
        for r in csv.DictReader(stream):
            tip=float(r['tip_mu'])
            if r['variant']!='box' or float(r['floor_mu'])!=FLOOR or tip not in arms:
                continue
            if tip in records[r['file']]:
                raise ValueError(f'Duplicate row for {r["file"]} / {tip}')
            records[r['file']][tip]=r
    return records


def aggregate(rows,split,condition):
    out=dict(split=split,condition=condition,n=len(rows),pass_changes=sum(r['pass_changed'] for r in rows))
    for k in METRICS:
        values=[float(r[k]) for r in rows]
        out[k+'_mean']=float(np.mean(values))
        out[k+'_median']=float(np.median(values))
    return out


def run(args):
    groups=defaultdict(list)
    refs=packed_rows(args.results/'scores_A.csv',TIPS[:1])
    aa=schedule(args.manifest,'A')
    assert len(aa)==len(refs)==100
    basematch=0.
    for item in aa:
        record,_=load_record(args.raw/item['file'])
        meas=placement(record['ob'])
        a,b=[score(record,meas,'box',FLOOR,tip) for tip in TIPS]
        old=refs[item['file']][TIPS[0]]
        basematch=max(basematch,max(abs(float(old[k])-float(a[k])) for k in FIELDS))
        assert pass_value(old['sim_pass'])==pass_value(a['sim_pass'])
        groups['A'].append(paired(item,a,b))
    if basematch>1e-10:
        raise ValueError('Canonical A replay differs from archived model')
    refs=packed_rows(args.results/'scores_B.csv',TIPS)
    bb=schedule(args.manifest,'B')
    assert len(bb)==len(refs)==400
    for item in bb:
        rows=refs[item['file']]
        if set(rows)!=set(TIPS):
            raise ValueError(f'Incomplete B pair for {item["file"]}')
        groups['B'].append(paired(item,rows[TIPS[0]],rows[TIPS[1]]))
    rows=groups['A']+groups['B']
    activity=defaultdict(list)
    for row in rows:
        key=(row['split'],row['s'],row['t_rad'])
        activity[key].append(row)
    summaries=[aggregate(data,split,'all') for split,data in groups.items()]
    for (split,s,t),records in sorted(activity.items()):
        summaries.append(aggregate(records,split,f's={s:.1f},t={t:+.1f}'))
    args.out.mkdir(parents=True,exist_ok=True)
    write_csv(args.out/'trials.csv',rows)
    write_csv(args.out/'summary.csv',summaries)
    write_json(args.out/'method.json',dict(
        status='exploratory A/B two-point contrast, declared before running; primary models unchanged',
        model='native box; elliptic cone; calibrated ground friction fixed at 0.25',
        tip_coefficients=list(TIPS),units='millimetres, degrees, newtons',
        endpoint='last/first 10 ms median poses in initial edge frame, exactly the placement definition',
        changes='prediction at tip .50 minus prediction at .25; absolute difference taken trial by trial before averaging',
        force='change in vector force RMSE against the same physical trace; not pairwise difference between simulated force vectors',
        n_A=len(aa),n_B=len(bb),max_A_replay_absolute_discrepancy=basematch,
        B_scores_sha256=sha(args.results/'scores_B.csv'),A_scores_sha256=sha(args.results/'scores_A.csv'),
        manifest_sha256=sha(args.manifest),
        limits='a two-point model perturbation, one centered action vs four selected oblique actions; no formal structural identifiability test'))
    for g in summaries[:2]:
        print(g)


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--raw',type=Path,required=True)
    a.add_argument('--results',type=Path,default=ROOT/'results')
    a.add_argument('--manifest',type=Path,default=ROOT/'design/sampling/工况分配候选.csv')
    a.add_argument('--out',type=Path,default=ROOT/'results/tip_sensitivity')
    run(a.parse_args())

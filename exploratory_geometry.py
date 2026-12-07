"""E-only one-at-a-time sensitivity to contact geometry and inertial assumptions.

All perturbations are numeric scenarios from design/geometry_followup.json.
They are outside the primary held-out comparison. The model, data and outcomes
for C and D are never read, and this analysis fits no parameter.
"""
import argparse
import csv
from functools import lru_cache
import hashlib
import json
from multiprocessing import Pool
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import pandas as pd

from physics import build_model, model_xml
from simrun import InvalidSignal, compilation_target, load_record, native, passes, placement, smooth, wrap

ROOT=Path(__file__).resolve().parent
DESIGN_PATH=ROOT/'design'/'geometry_followup.json'
DESIGN=json.loads(DESIGN_PATH.read_text())
FACE_TANGENT_SIGN=-1.  # side 0 runs from local +X to -X
VARS={v['name']:v for v in DESIGN['variants']}
FIELDS=['normalized_loss','force_RMSE_N','yaw_abs_error_deg','lateral_abs_error_mm',
        'yaw_signed_error_deg','lateral_signed_error_mm','yaw_amplitude_error_deg','lateral_amplitude_error_mm']


@lru_cache(maxsize=13)
def compiled(name):
    v=VARS[name];key,delta=v['parameter'],v['delta']
    xml=ET.fromstring(model_xml('box',DESIGN['floor_mu'],DESIGN['tip_mu']))
    if key=='radius_mm':
        xml.find(".//geom[@name='tip']").set('size', f'{(4.75+delta)/1000:.12g} .009')
    if key in ['com_x_mm','com_y_mm']:
        xyz=[delta/1000 if key=='com_x_mm' else 0.,delta/1000 if key=='com_y_mm' else 0.,0.]
        ref=build_model('box',DESIGN['floor_mu'],DESIGN['tip_mu'])
        ET.SubElement(xml.find(".//body[@name='square']"),'inertial',
              pos=' '.join(map(str,xyz)),mass=str(ref.body_mass[1]),
              diaginertia=' '.join(f'{v:.17g}' for v in ref.body_inertia[1]))
    m=mujoco.MjModel.from_xml_string(ET.tostring(xml,encoding='unicode')); d=mujoco.MjData(m)
    return m,d,m.geom('block').id,m.geom('tip').id


def run_trial(record,real,name):
    v=VARS[name];key,delta=v['parameter'],v['delta']
    tip=record['tip'];init=record['init'];yaw=2*np.arctan2(init[-1],init[3])
    if key in ['tip_normal_mm','tip_tangent_mm']:
        unit=np.array([-np.sin(yaw),np.cos(yaw)]) if key=='tip_normal_mm' else (
                    FACE_TANGENT_SIGN*np.array([np.cos(yaw),np.sin(yaw)]))
        tip=np.ascontiguousarray(tip+(delta/1000)*unit)
    if key=='initial_yaw_deg':
        y=yaw+np.deg2rad(delta);init=init.copy();init[3:7]=[np.cos(y/2),0.,0.,np.sin(y/2)]
    m,d,block_id,tip_id=compiled(name)
    n=len(tip);poses=np.empty((n,3));forces=np.empty((n,2))
    ans=native()(m._address,d._address,n,tip,record['vel'],init,block_id,tip_id,poses,forces)
    if ans: raise RuntimeError(f'{name} in {record["name"]}: invalid step {ans}')
    pred=placement(poses);lat=pred[1]-real[1];yaw=np.rad2deg(wrap(np.deg2rad(pred[2]-real[2])))
    f=(smooth(forces,21)-record['f'])[record['active']]
    gt,sp=passes(real),passes(pred)
    return dict(model=name,normalized_loss=(lat/2.)**2+(yaw/3.)**2,
          force_RMSE_N=np.sqrt(np.mean(np.sum(f*f,axis=1))),
          yaw_abs_error_deg=abs(yaw),lateral_abs_error_mm=abs(lat),
          yaw_signed_error_deg=yaw,lateral_signed_error_mm=lat,
          yaw_amplitude_error_deg=abs(pred[2])-abs(real[2]),lateral_amplitude_error_mm=abs(pred[1])-abs(real[1]),
          label=('TP' if gt else 'FP') if sp else ('FN' if gt else 'TN'),
          pred_advance_mm=pred[0],pred_lateral_mm=pred[1],pred_yaw_deg=pred[2])


def worker(args):
    raw,meta=args
    try:
        record,_=load_record(raw/meta['filename'])
    except InvalidSignal as e:
        return [],[dict(file=meta['filename'],reason=str(e))]
    real=placement(record['ob'])
    trials=[]
    for name in VARS:
        result=run_trial(record,real,name)
        trials.append(dict(file=meta['filename'],s=float(meta['s']),t_rad=float(meta['t_rad']),rep=int(meta['rep']),**result))
    return trials,[]


def summarize(g):
    counts=g.label.value_counts();d=dict(n=len(g))
    for k in ['TP','FP','FN','TN']:d[k]=int(counts.get(k,0))
    for f in FIELDS:d[f]=g[f].mean()
    return d


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--raw-dir',type=Path,required=True)
    parser.add_argument('--out',type=Path,default=ROOT/'results'/'geometry_sensitivity')
    parser.add_argument('--jobs',type=int,default=3)
    args=parser.parse_args()
    with args.manifest.open(newline='') as stream:
        action_rows=[r for r in csv.DictReader(stream) if r['split']=='E']
    assert len(action_rows)==DESIGN['trials'] and len({(r['s'],r['t_rad']) for r in action_rows})==DESIGN['unique_actions']
    compilation_target()
    trials=[];excluded=[]
    with Pool(args.jobs) as pool:
        for i,(scores,skipped) in enumerate(pool.imap(worker,((args.raw_dir,r) for r in action_rows),chunksize=2)):
            trials.extend(scores);excluded.extend(skipped)
            if (i+1)%100==0:print(f'Known-action records {i+1}/{len(action_rows)}',flush=True)
    args.out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(excluded,columns=['file','reason']).to_csv(args.out/'exclusions.csv',index=False)
    df=pd.DataFrame(trials)
    df.to_csv(args.out/'paired_trials_E.csv',index=False)
    cells=[]
    for (model,s,t),g in df.groupby(['model','s','t_rad']):
        cells.append(dict(model=model,s=s,t_rad=t,**summarize(g)))
    action=pd.DataFrame(cells)
    action.to_csv(args.out/'per_action_E.csv',index=False)
    summary=[]
    for model,g in action.groupby('model'):
        agg=dict(model=model,actions=len(g),**g[['n','TP','FP','FN','TN']].sum().astype(int).to_dict(),
                 **g[FIELDS].mean().to_dict())
        summary.append(agg)
    res=pd.DataFrame(summary)
    res['average_condition_delta_loss']=res.normalized_loss-res.loc[res.model=='baseline','normalized_loss'].iloc[0]
    res.to_csv(args.out/'summary_E.csv',index=False)
    # Machine-readable intervention magnitudes and compiled inertial properties.
    info={}
    for name in VARS:
        m,_,_,tid=compiled(name)
        info[name]=dict(input=VARS[name],radius_m=m.geom_size[tid,0],body_mass_kg=m.body_mass[1],
                        body_local_COM_m=m.body_ipos[1].tolist(),principal_inertia_kgm2=m.body_inertia[1].tolist())
    details=dict(scope='E-only, post-primary exploratory, one factor at a time; no parameter selection',
                 design_sha256=hashlib.sha256(DESIGN_PATH.read_bytes()).hexdigest(),
                 accepted_trials=int(df.file.nunique()),excluded_count=len(excluded),models=info)
    (args.out/'metadata.json').write_text(json.dumps(details,indent=2)+'\n')


if __name__=='__main__':
    main()

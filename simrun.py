"""Fit and evaluate the frozen MIT planar pushing trial-level experiments.

Run one stage at a time, keeping C sealed until calibration and F are locked,
and D sealed until lock-c. Only prescribed rod motion and initial measured pose
are inputs to simulation. Subsequent force and object poses are used for scoring.
"""

import argparse
import csv
import ctypes
import functools
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time

import mujoco
import numpy as np
from physics import VARIANTS, model_xml

ROOT = Path(__file__).resolve().parent
DT = .001
STAGES = ['calibrate-floor','calibrate-tip','score-e','score-c','lock-c','score-d']
FLOOR_GRID = tuple(i / 40 for i in range(2, 19))
TIP_GRID = tuple(i / 20 for i in range(1, 21))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, payload):
    tmp = path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def write_csv(path, rows):
    if not rows:
        raise ValueError(f'No rows for {path.name}')
    tmp = path.with_suffix('.csv.tmp')
    with tmp.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def compilation_target():
    if mujoco.__version__ != '3.3.7':
        raise ValueError(f'MuJoCo 3.3.7 required, found {mujoco.__version__}')
    install = Path(mujoco.__file__).resolve().parent
    libraries = list(install.glob('libmujoco.so.3.3.7')) + list(install.glob('libmujoco.3.3.7.dylib'))
    if len(libraries) != 1:
        raise RuntimeError(f'Cannot find the MuJoCo 3.3.7 shared library in {install}')
    source = ROOT / 'native_step.c'
    fingerprint = hashlib.sha256((sha(source) + str(install) + platform.platform()).encode()).hexdigest()[:16]
    binary = ROOT / '.build' / f'step-{fingerprint}.so'
    if not binary.exists():
        binary.parent.mkdir(exist_ok=True)
        tmp = binary.with_suffix(f'.{os.getpid()}.so')
        compiler = os.environ.get('CC') or shutil.which('cc')
        if not compiler:
            raise RuntimeError('A C compiler is required for the native MuJoCo timeline.')
        cmd = [compiler, '-O2','-fPIC','-shared', '-ffp-contract=off', '-I'+str(install/'include'),
               str(source), str(libraries[0]), '-lm','-Wl,-rpath,'+str(install),'-o',str(tmp)]
        subprocess.run(cmd, check=True)
        tmp.replace(binary)
    return binary


@functools.lru_cache(maxsize=1)
def native():
    fn = ctypes.CDLL(str(compilation_target())).push_rollout
    array = np.ctypeslib.ndpointer(np.float64, flags='C_CONTIGUOUS')
    fn.argtypes = [ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,array,array,array,
                   ctypes.c_int,ctypes.c_int,array,array]
    fn.restype = ctypes.c_int
    return fn


@functools.lru_cache(maxsize=4)
def model_state(variant):
    # Dedicated mutable instance, separate from the public immutable model cache.
    model = mujoco.MjModel.from_xml_string(model_xml(variant))
    block, tip = model.geom('block').id, model.geom('tip').id
    mask = ((model.pair_geom1==block)&(model.pair_geom2==tip)) | ((model.pair_geom2==block)&(model.pair_geom1==tip))
    assert np.count_nonzero(mask)==1 and model.nq==9 and model.nv==8
    return model, mujoco.MjData(model), block, tip, mask


def smooth(vals, width):
    kernel = np.ones(width) / width
    return np.stack([np.convolve(np.pad(col,width//2,mode='edge'),kernel,'valid')
                     for col in vals.T],axis=1)


class InvalidSignal(ValueError):
    """Predeclared signal-quality exclusion, not a simulation failure."""


def load_record(path):
    raw = json.loads(path.read_text())
    channels = {}
    qc = {}
    for key, width in [('tip_pose',3),('object_pose',4),('ft_wrench',3)]:
        try:
            a = np.asarray(raw[key],dtype=float)
        except (KeyError,TypeError,ValueError) as err:
            raise InvalidSignal('missing or nonnumeric '+key) from err
        if a.ndim!=2 or len(a)<3 or a.shape[1]<width or not np.isfinite(a[:,:width]).all():
            raise InvalidSignal('malformed, incomplete or nonfinite '+key)
        a = a[np.argsort(a[:,0])]
        a = a[np.r_[True,np.diff(a[:,0])>0]]
        if len(a)<3:
            raise InvalidSignal('too few distinct timestamps '+key)
        delta = np.diff(a[:,0]); qc[key+'_count']=len(a)
        qc[key+'_median_interval_ms']=float(np.median(delta)*1000)
        qc[key+'_max_gap_ms']=float(delta.max()*1000)
        if delta.max()>.1:
            raise InvalidSignal('native gap above 100 ms '+key)
        channels[key] = a
    start = max(a[0,0] for a in channels.values()); end=min(a[-1,0] for a in channels.values())
    if not .3<=end-start<=2:
        raise InvalidSignal('common interval outside 0.30–2.0 s')
    times = np.arange(0,end-start,DT)
    def sync(key,cols):
        a=channels[key]
        return np.stack([np.interp(times,a[:,0]-start,np.unwrap(a[:,i]) if key=='object_pose' and i==3 else a[:,i]) for i in cols],axis=1)
    tip=smooth(sync('tip_pose',(1,2)),11)
    force=smooth(sync('ft_wrench',(1,2)),21)
    obj=sync('object_pose',(1,2,3))
    initial=np.median(obj[:20],axis=0); origin=initial[:2].copy()
    tip-=origin; obj[:,:2]-=origin
    travel=tip[-1]-tip[0]; distance=np.linalg.norm(travel)
    if not .005<=distance<=.015:
        raise InvalidSignal('tip travel outside 5–15 mm')
    progress=((tip-tip[0])@travel)/(travel@travel)
    active=(progress>=.1)&(progress<=.9)
    if active.sum()<20:
        raise InvalidSignal('under 20 active-grid timestamps')
    obs=channels['object_pose']
    max_jump=np.linalg.norm(np.diff(obs[:,1:3],axis=0),axis=1).max()*1000
    turn_jump=np.rad2deg(np.abs(np.diff(np.unwrap(obs[:,3]))).max())
    qc.update(duration_s=end-start,tip_travel_mm=distance*1000,active_count=int(active.sum()),
              object_max_step_mm=max_jump,object_max_yaw_step_deg=turn_jump,
              object_jump_flag=bool(max_jump>5 or turn_jump>15))
    h=initial[2]/2
    state=np.array([0.,0.,.0065,np.cos(h),0.,0.,np.sin(h)])
    return dict(name=path.name,tip=np.ascontiguousarray(tip),vel=np.ascontiguousarray(np.gradient(tip,DT,axis=0)),
                ob=obj,f=force,active=active,init=state,times=times),qc


def rollout(record,variant,floor_mu,tip_mu):
    model,state,block,tip,tip_mask=model_state(variant)
    # MuJoCo reads pair_friction at each collision. Only the two tangential
    # entries differ between runs. Cache one model/data pair per process/variant.
    model.pair_friction[:,:2]=floor_mu
    model.pair_friction[tip_mask,:2]=tip_mu
    n=len(record['ob']); poses=np.empty((n,3)); forces=np.empty((n,2))
    ret=native()(model._address,state._address,n,record['tip'],record['vel'],record['init'],block,tip,poses,forces)
    if ret: raise FloatingPointError(f'invalid MuJoCo run {record["name"]}: {ret}')
    return poses,forces


def wrap(x):
    return np.arctan2(np.sin(x),np.cos(x))


def placement(poses):
    unwrapped=poses.copy(); unwrapped[:,2]=np.unwrap(unwrapped[:,2])
    start=np.median(unwrapped[:10],axis=0); end=np.median(unwrapped[-10:],axis=0)
    dx,dy=(end[:2]-start[:2])*1000; a=start[2]
    return np.array([np.sin(a)*dx-np.cos(a)*dy,np.cos(a)*dx+np.sin(a)*dy,np.degrees(wrap(end[2]-a))])


def passes(placement_state):
    a,l,y=placement_state
    return bool(a>=6 and abs(l)<=2 and abs(y)<=3)


def score(record,real,variant,floor,tip,trace=False):
    poses,forces=rollout(record,variant,floor,tip)
    pred=placement(poses); lat=pred[1]-real[1]
    yaw=np.rad2deg(wrap(np.deg2rad(pred[2]-real[2])))
    force=smooth(forces,21); error=(force-record['f'])[record['active']]
    real_pass=passes(real); sim_pass=passes(pred)
    label=('TP' if real_pass else 'FP') if sim_pass else ('FN' if real_pass else 'TN')
    result=dict(real_pass=real_pass,sim_pass=sim_pass,label=label)
    for prefix,value in [('real',real),('sim',pred)]:
        result.update(zip([prefix+'_advance_mm',prefix+'_lateral_mm',prefix+'_yaw_deg'],value,strict=True))
    result.update(lateral_yaw_loss=(lat/2)**2+(yaw/3)**2,lateral_mae_mm=abs(lat),yaw_mae_deg=abs(yaw),
                  force_vec_rmse_N=np.sqrt(np.mean(np.sum(error**2,axis=1))),
                  endpoint_position_mm=1000*np.linalg.norm(poses[-1,:2]-record['ob'][-1,:2]),
                  endpoint_angle_deg=abs(np.rad2deg(wrap(poses[-1,2]-record['ob'][-1,2]))))
    if trace: return result,poses,force
    return result


def repeat_ids(spec):
    ids=[]
    for part in filter(None,spec.split('|')):
        bits=part.split('..')
        ids.extend(range(int(bits[0]),int(bits[-1])+1))
    return ids


def schedule(manifest,split):
    items=[]
    with manifest.open(encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            if r['split']!=split: continue
            for rep in repeat_ids(r['planned_reps_after_official_QC']):
                file=Path(r['member_template'].format(rep4=f'{rep:04d}')).name
                items.append(dict(split=split,file=file,s=float(r['s']),t_rad=float(r['t_rad']),rep=rep))
    if not items or len({i['file'] for i in items})!=len(items): raise ValueError('invalid manifest rows for '+split)
    return items


def evaluate_task(task):
    meta,raw,arms=task
    try:
        record,qc=load_record(raw/meta['file'])
    except InvalidSignal as exc:
        return [],{**meta,'status':'excluded','reason':str(exc)}
    real=placement(record['ob']); rows=[]; cache={}
    for variant,arm,floor,tip in arms:
        key=variant,floor,tip
        if key not in cache: cache[key]=score(record,real,variant,floor,tip)
        rows.append({**meta,'variant':variant,'arm':arm,'floor_mu':floor,'tip_mu':tip,**cache[key]})
    return rows,{**meta,'status':'included','reason':'',**qc}


def grouped_means(rows,columns,metric):
    pooled={}
    for row in rows:
        key=tuple(row[k] for k in columns)
        pooled.setdefault(key,{}).setdefault((row['s'],row['t_rad']),[]).append(float(row[metric]))
    return [(g,float(np.mean([np.mean(values) for values in actions.values()]))) for g,actions in pooled.items()]


def fit_grid(rows,variants,stage):
    var,metric=('floor_mu','force_vec_rmse_N') if stage=='calibrate-floor' else ('tip_mu','lateral_yaw_loss')
    curve=[dict(variant=variant,**{var:mu,'loss':loss}) for (variant,mu),loss in grouped_means(rows,('variant',var),metric)]
    fits={}
    for variant in variants:
        values=[r for r in curve if r['variant']==variant]
        best=min(r['loss'] for r in values)
        matches=[r[var] for r in values if abs(r['loss']-best)<=1e-12]
        fits[variant]=min(matches,key=lambda mu:(abs(mu-.25),mu))
    return {'metric':metric,'by_variant':fits},curve


def eval_arms(floor_fit,tip_fit,physical,split,winner):
    variants=VARIANTS if split!='D' else list(dict.fromkeys(['box',winner]))
    arms=[('box','legacy25',.25,.25),('box','legacy50',.25,.5),('box','default',1.,.25)]
    for v in variants:
        arms.append((v,'deploy',floor_fit[v],physical))
        if split!='D':
            arms.extend([(v,'common',.25,physical),(v,'Bfit',floor_fit[v],tip_fit[v])])
    return arms


def c_lock(out):
    path=out/'scores_C.csv'
    with path.open(newline='') as f:
        deploy=[r for r in csv.DictReader(f) if r['arm']=='deploy']
    losses=dict((k[0],value) for k,value in grouped_means(deploy,('variant',),'lateral_yaw_loss'))
    assert set(losses)==set(VARIANTS)
    minimum=min(losses.values()); winner=next(v for v in VARIANTS if losses[v]<=minimum+1e-12)
    write_json(out/'c_lock.json',dict(winner=winner,loss_by_variant=losses,
               selection='condition-equal placement loss on deploy arms, registration order resolves ties within 1e-12',
               c_score_sha256=sha(path),floor_fit_sha256=sha(out/'floor_fit.json'),tip_fit_sha256=sha(out/'tip_fit.json'),
               c_config_sha256=sha(out/'run_C.json')))
    return winner


def run(args):
    out=args.out;out.mkdir(parents=True,exist_ok=True)
    if args.stage=='lock-c':
        print(c_lock(out),flush=True);return
    floor_stage=args.stage=='calibrate-floor';tip_stage=args.stage=='calibrate-tip'
    split='A' if floor_stage else 'B' if tip_stage else args.stage[-1].upper()
    jobs=args.jobs
    if floor_stage:
        arms=[(v,'A_fit',mu,.25) for v in VARIANTS for mu in FLOOR_GRID]
    else:
        floors=json.loads((out/'floor_fit.json').read_text())['by_variant']
        if tip_stage:
            arms=[(v,'B_fit',floors[v],mu) for v in VARIANTS for mu in TIP_GRID]
        else:
            tips=json.loads((out/'tip_fit.json').read_text())['by_variant']
            physical=args.physical_tip
            if physical is None:
                physical=float(json.loads(args.physical_tip_file.read_text())['fixed_tip_mu'])
            winner=None
            if split=='D':
                lock=json.loads((out/'c_lock.json').read_text());winner=lock['winner']
                for file,field in [('floor_fit.json','floor_fit_sha256'),('tip_fit.json','tip_fit_sha256'),('run_C.json','c_config_sha256'),('scores_C.csv','c_score_sha256')]:
                    if sha(out/file)!=lock[field]:raise ValueError('C lock mismatch: '+file)
                c_config=json.loads((out/'run_C.json').read_text())
                for name,expected_hash in c_config['scoring_code_sha256'].items():
                    if sha(ROOT/name)!=expected_hash:raise ValueError('Scoring source changed after C: '+name)
                if next(a[-1] for a in c_config['arms'] if a[1]=='deploy')!=physical:raise ValueError('F parameter changed after selection')
            arms=eval_arms(floors,tips,physical,split,winner)
    items=schedule(args.manifest,split)
    compilation_target()
    for item in items:
        if not (args.raw/item['file']).is_file():raise FileNotFoundError(args.raw/item['file'])
    metadata=dict(stage=args.stage,split=split,manifest_sha256=sha(args.manifest),arms=arms,
                  n_planned=len(items),numpy=np.__version__,mujoco=mujoco.__version__)
    if split in ('C','D'):
        metadata['scoring_code_sha256']={k:sha(ROOT/k) for k in ('simrun.py','physics.py','native_step.c')}
    write_json(out/f'run_{split}.json',metadata)
    tasks=[(m,args.raw,arms) for m in items]
    rows=[];qc=[];start=time.monotonic()
    with mp.Pool(jobs) as pool:
        for i,(scores,info) in enumerate(pool.imap_unordered(evaluate_task,tasks,chunksize=1),1):
            rows.extend(scores);qc.append(info)
            if i%50==0 or i==len(tasks):
                print(f'{split} {i}/{len(tasks)} {time.monotonic()-start:.1f} s',flush=True)
    order={x['file']:k for k,x in enumerate(items)}
    qc.sort(key=lambda r:order[r['file']]);rows.sort(key=lambda r:order[r['file']])
    qc_cols=dict.fromkeys(k for r in qc for k in r)
    write_csv(out/f'qc_{split}.csv',[{k:r.get(k,'') for k in qc_cols} for r in qc])
    seen=set((r['s'],r['t_rad']) for r in rows);expected=set((m['s'],m['t_rad']) for m in items)
    if seen!=expected:raise RuntimeError('no valid trial for condition(s) '+str(expected-seen))
    write_csv(out/f'scores_{split}.csv',rows)
    if floor_stage or tip_stage:
        fit,curve=fit_grid(rows,VARIANTS,args.stage);prefix='floor' if floor_stage else 'tip'
        write_csv(out/(prefix+'_grid.csv'),curve)
        write_json(out/(prefix+'_fit.json'),{**fit,'score_sha256':sha(out/f'scores_{split}.csv'),
                   'config_sha256':sha(out/f'run_{split}.json'),'manifest_sha256':sha(args.manifest)})
        print(fit,flush=True)


def cli():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=STAGES)
    p.add_argument('--raw',type=Path,default=ROOT.parent/'raw')
    p.add_argument('--manifest',type=Path,default=ROOT/'design/sampling/工况分配候选.csv')
    p.add_argument('--out',type=Path,default=ROOT/'results')
    p.add_argument('--physical-tip',type=float)
    p.add_argument('--physical-tip-file',type=Path,default=ROOT/'results/friction/fixed_tip.json')
    p.add_argument('--jobs',type=int,default=min(8,os.cpu_count() or 1))
    args=p.parse_args()
    if args.jobs<1:p.error('jobs must be positive')
    run(args)


if __name__=='__main__':cli()

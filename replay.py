"""Generate two retrospective case replays from checksummed MIT rect1 recordings."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import mujoco
import numpy as np

from simrun import load_record, placement, score

HERE = Path(__file__).resolve().parent
CASES = {2: 'New false reject', 64: 'False pass corrected on a different tolerance'}
COLORS = {'Measured':'#14655d','Tip 0.25':'#305995','Tip 0.50':'#aa4a28'}


def edge_frame(poses):
    poses = poses.copy()
    poses[:,2] = np.unwrap(poses[:,2])
    def relative(series, origin):
        xy = (series[...,:2] - origin[:2]) * 1000
        c,s = np.cos(origin[2]), np.sin(origin[2])
        angle = series[...,2] - origin[2]
        return np.stack((s*xy[...,0]-c*xy[...,1],c*xy[...,0]+s*xy[...,1],
                         np.rad2deg(np.arctan2(np.sin(angle), np.cos(angle)))),axis=-1)
    start = np.median(poses[:10], axis=0)
    return relative(poses,start),relative(np.median(poses[-10:],axis=0),start),start


def generate_case(path):
    rec, qc = load_record(path)
    if rec is None:
        raise ValueError(f"{path.name} did not pass quality checks: {qc}")
    measured = rec['ob']
    _, m25, f25 = score(rec, placement(measured), 'box', .25, .25, trace=True)
    _, m50, f50 = score(rec, placement(measured), 'box', .25, .50, trace=True)
    names = ('Measured','Tip 0.25','Tip 0.50')
    data = {}
    n = len(measured)
    indices = np.unique(np.r_[np.arange(0,n,5), n-1])
    for label,pose,forces in zip(names,(measured,m25,m50),
                                 (rec['f'],f25,f50),strict=True):
        trace,endpoint,_ = edge_frame(pose)
        data[label] = {'x': np.column_stack((trace, np.linalg.norm(forces,axis=1)))[indices].round(5).tolist(),
                       'v': endpoint.round(5).tolist()}
    _,_,origin = edge_frame(measured)
    xy = (rec['tip'] - origin[:2])*1000
    c,s = np.cos(origin[2]),np.sin(origin[2])
    tip = np.column_stack((s*xy[:,0]-c*xy[:,1], c*xy[:,0]+s*xy[:,1]))
    return {'time': (indices*.001).round(5).tolist(), 'tip':tip[indices].round(4).tolist(),
            'channels':data, 'file':path.name, 'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}


def figure(cases, out):
    fig,ax = plt.subplots(2,2,figsize=(10.4,6.6),sharex='col',layout='constrained')
    for idx,rep in enumerate([64,2]):
        case = cases[str(rep)]
        for col,column in enumerate([1,2]):
            a=ax[idx,col]
            bound = 2 if col==0 else 3
            a.axhspan(-bound,bound,color='#e7efec',zorder=-2)
            for label,series in case['channels'].items():
                a.plot(case['time'],np.array(series['x'])[:,column],color=COLORS[label],linewidth=2,
                       linestyle='-' if label=='Measured' else ('--' if label=='Tip 0.25' else ':'),label=label)
            for edge in (-bound,bound):
                a.axhline(edge,color='#64716e',lw=.8,ls='--')
            a.axhline(0,color='#9da7a4',lw=.7)
            a.set_title(f'#{rep:04d}  ·  '+('Lateral displacement' if col==0 else 'Yaw change'),loc='left',size=11,weight='bold')
            a.set_ylabel('mm' if col==0 else 'deg')
            if idx==1: a.set_xlabel('Time from synchronized start (s)')
            a.spines[['top','right']].set_visible(False)
            if idx==0 and col==0: a.legend(frameon=False,ncol=3,fontsize=8,loc='upper left')
    fig.suptitle('One nominal push, two distinct decision errors',ha='left',x=.015,weight='bold',size=16)
    fig.savefig(out,dpi=180,bbox_inches='tight',facecolor='white')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-dir',type=Path,required=True,help='Historical MIT records from fetch_data.py --historical')
    parser.add_argument('--out',type=Path,default=HERE/'results'/'figures'/'case_replay.html')
    args=parser.parse_args()
    if mujoco.__version__ != '3.3.7': raise RuntimeError('Require MuJoCo 3.3.7')
    cases = {}
    for rep in CASES:
        casefile = args.raw_dir/f'motion_surface=plywood_shape=rect1_a=0_v=20_i=0.000_s=0.300_t=-0.500_rep={rep:04d}.json'
        cases[str(rep)]=generate_case(casefile)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    view = (HERE/'assets'/'case_replay_template.html').read_text(encoding='utf-8')
    args.out.write_text(view.replace('__DATA__',json.dumps(cases,separators=(',',':'))),encoding='utf-8')
    figure(cases,args.out.with_name('case_study.png'))
    print(json.dumps({r:{k:v['v'] for k,v in c['channels'].items()} for r,c in cases.items()},indent=2))


if __name__ == '__main__':
    main()

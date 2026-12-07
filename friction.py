"""Estimate pusher friction only on independently observed sliding segments."""
import argparse
import csv
import json
from pathlib import Path
import re
import warnings

import numpy as np
from scipy.signal import savgol_filter
from scipy.stats import theilslopes

DT = 0.004
HALF_SIDE = 0.045
TIP_RADIUS = 0.00475
SEED = 20261205
DEFAULT = dict(window=11, speed_mm=3., min_fn=.50, gap_mm=1.5, shift_ms=0., offset_x=0., offset_y=0.)
VARIATIONS = {
    'primary': {}, 'speed2': {'speed_mm':2.}, 'speed5': {'speed_mm':5.},
    'fn035': {'min_fn':.35}, 'fn075': {'min_fn':.75},
    'early_force':{'shift_ms':-4.}, 'late_force':{'shift_ms':4.},
    'offset_x_plus':{'offset_x':.1}, 'offset_x_minus':{'offset_x':-.1},
    'offset_y_plus':{'offset_y':.1}, 'offset_y_minus':{'offset_y':-.1},
    'short_filter':{'window':7}, 'long_filter':{'window':15},
    'gap1':{'gap_mm':1.}, 'gap2':{'gap_mm':2.},
}


def write_csv(path, rows):
    if not rows:
        path.write_text('')
        return
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def monotonic(rows):
    a=np.asarray(rows, dtype=float)
    if a.ndim!=2 or a.shape[0]<20 or a.shape[1]<4 or not np.isfinite(a[:,:4]).all():
        raise ValueError('incomplete/nonfinite stream')
    a=a[np.argsort(a[:,0],kind='stable')]
    return a[np.r_[True,np.diff(a[:,0])>0]]


def prep(path):
    data=json.loads(path.read_text())
    streams=[monotonic(data[k]) for k in ('tip_pose','object_pose','ft_wrench')]
    start=max(a[0,0] for a in streams)
    stop=min(a[-1,0] for a in streams)
    t=np.arange(0.,stop-start,DT)
    if len(t)<35:
        raise ValueError('insufficient common time support')
    signals=[]
    valid=np.ones(len(t),dtype=bool)
    for i,arr in enumerate(streams):
        tt=arr[:,0]-start
        xyz=arr[:,1:4].copy()
        if i<2:
            xyz[:,2]=np.unwrap(xyz[:,2])
        signals.append(np.column_stack([np.interp(t,tt,y) for y in xyz.T]))
        loc=np.clip(np.searchsorted(tt,t),1,len(tt)-1)
        valid&=(tt[loc]-tt[loc-1])<=.0120001
    return (t,valid,*signals)


def project(v,n):
    return np.einsum('ij,ij->i',v,n)


def perp(v):
    return np.column_stack([-v[:,1],v[:,0]])


def geometry(pre,window):
    t,valid,tip,obj,f=pre
    tip0=savgol_filter(tip,window,2,axis=0)
    obj0=savgol_filter(obj,window,2,axis=0)
    vt=savgol_filter(tip,window,2,deriv=1,delta=DT,axis=0)
    vo=savgol_filter(obj,window,2,deriv=1,delta=DT,axis=0)
    axis_x=np.column_stack([np.cos(obj0[:,2]),np.sin(obj0[:,2])])
    axis_y=perp(axis_x)
    delta=tip0[:,:2]-obj0[:,:2]
    bx=project(delta,axis_x)
    by=project(delta,axis_y)
    use_x=np.abs(bx)>np.abs(by)
    side=2*use_x+(np.where(use_x,bx,by)>0)
    n=np.where(use_x[:,None],axis_x,axis_y)*np.where(np.where(use_x,bx,by)>=0,1,-1)[:,None]
    tang=perp(n)
    local_t=project(delta,tang)
    gap=np.maximum(np.abs(bx),np.abs(by))-HALF_SIDE-TIP_RADIUS
    arm_object=HALF_SIDE*n+local_t[:,None]*tang
    # Evaluate both velocities at the *same* point on the moving square edge.
    # The measured rod surface can be separated by a small reconstruction gap.
    v_tip=vt[:,:2]+vt[:,2,None]*perp(arm_object-delta)
    v_object=vo[:,:2]+vo[:,2,None]*perp(arm_object)
    vrel=1000*project(v_tip-v_object,tang)
    good=np.convolve(valid.astype(int),np.ones(window,dtype=int),mode='same')==window
    # Eliminate native tracking jumps that cannot be unwrapped into smooth planar motion.
    # A bad gap's whole differentiation stencil is already flagged by good.
    pusher_speed=1000*np.linalg.norm(vt[:,:2],axis=1)
    f=savgol_filter(f[:,:2],window,2,axis=0)
    # A force bias requires a demonstrably free, stationary rod (at least 40 ms).
    # If none is present retain the officially exported axes and offsets.
    free=(gap>.0025)&(pusher_speed<1.)&good
    is_free=contiguous(np.where(free,1,0),10)!=0
    zero=np.median(f[is_free],axis=0) if is_free.any() else np.zeros(2)
    return dict(t=t,side=side,n=n,tang=tang,gap=gap,local_t=local_t,
                pusher_speed=pusher_speed,vrel=vrel,good=good,
                force=f-zero,zeroed=bool(is_free.any()),pusher_rot=vt[:,2])


def contiguous(labels,min_samples):
    boundaries=np.r_[0,np.flatnonzero(labels[1:]!=labels[:-1])+1,len(labels)]
    status=np.zeros(len(labels),dtype=int)
    for a,b in zip(boundaries,boundaries[1:]):
        if labels[a]!=0 and b-a>=min_samples:
            status[a:b]=labels[a]
    return status


def get_noise(paths):
    quiet=[]
    for path in paths:
        g=geometry(prep(path),11)
        t=g['t']; stationary=(g['pusher_speed']<1.)&g['good']&((t<.2*t[-1])|(t>.8*t[-1]))
        quiet.extend(g['vrel'][stationary])
    if len(quiet)<30:
        raise ValueError('legacy data insufficient to estimate quiet speed MAD')
    a=np.array(quiet)
    return dict(legacy_trials=len(paths),quiet_samples=len(a),
                speed_sigma_mm_s=float(1.4826*np.median(np.abs(a-np.median(a)))),
                near_static_median_mm_s=float(np.median(a)))


def slip_segments(g,noise,cfg):
    t=g['t']
    ft=g['force']
    delta=cfg['shift_ms']/1000
    shifted=np.column_stack([np.interp(t+delta,t,axis,left=np.nan,right=np.nan) for axis in ft.T])
    shifted+=np.array([cfg['offset_x'],cfg['offset_y']])
    fn=project(shifted,g['n'])
    tangent_force=project(shifted,g['tang'])
    geometry_ok=(np.abs(g['gap'])*1000<=cfg['gap_mm'])
    away_from_corner=np.abs(g['local_t'])<=HALF_SIDE-.005
    moving=g['good']&(g['pusher_speed']>=5.)
    contact=moving&geometry_ok&away_from_corner&(fn>=cfg['min_fn'])
    cutoff=max(cfg['speed_mm'],4*noise)
    ideal=contact&(np.abs(g['vrel'])>=cutoff)
    lab=np.where(ideal,(1+g['side'])*np.sign(g['vrel']),0)
    # Difference between the first and last sample is at least 40 ms.
    segments=contiguous(lab,int(round(.040/DT))+1)
    slip=segments!=0
    sticklike=contact&(np.abs(g['vrel'])<cutoff)
    edges=np.r_[0,np.flatnonzero(segments[1:]!=segments[:-1])+1,len(segments)]
    seg=[]
    for a,b in zip(edges,edges[1:]):
        if not slip[a]: continue
        r=np.abs(tangent_force[a:b])/fn[a:b]
        opp=(tangent_force[a:b]*g['vrel'][a:b])<0
        seg.append(dict(start_s=float(t[a]),end_s=float(t[b-1]),frames=b-a,
                        slip_sign=int(np.sign(segments[a])),mu=float(np.median(r)),
                        opposition_fraction=float(opp.mean()),median_Fn_N=float(np.median(fn[a:b])),
                        median_abs_Ft_N=float(np.median(np.abs(tangent_force[a:b]))),
                        median_speed_mm_s=float(np.median(np.abs(g['vrel'][a:b])))))
    d=dict(samples=len(t),active_frames=int(moving.sum()),corner_frames=int((moving&~away_from_corner).sum()),
           contact_frames=int(contact.sum()),slip_frames=int(slip.sum()),near_stick_frames=int(sticklike.sum()),
           unknown_contact_frames=int((contact&~slip&~sticklike).sum()),
           outside_contact_qc_frames=int((moving&~contact).sum()),
           zeroed_from_free=bool(g['zeroed']),n_segments=len(seg),
           median_abs_pusher_spin_rad_s=float(np.median(abs(g['pusher_rot']))),
           speed_threshold_mm_s=cutoff)
    if seg:
        d['trial_mu']=float(np.median([s['mu'] for s in seg]))
        d['opposition_fraction']=float(np.mean((tangent_force[slip]*g['vrel'][slip])<0))
    else:
        d.update(trial_mu=np.nan,opposition_fraction=np.nan)
    return d,seg,(fn,tangent_force,slip,contact,cutoff)


def read_f_paths(manifest,raw):
    rows=[]
    with manifest.open(encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            if r['split']!='F':
                continue
            for section in r['planned_reps_after_official_QC'].split('|'):
                ends=[int(s) for s in section.split('..')]
                for rep in range(ends[0],ends[-1]+1):
                    name=Path(r['member_template'].replace('{rep4}',f'{rep:04d}')).name
                    rows.append((r['action_id'],float(r['s']),float(r['t_rad']),rep,raw/name))
    if len(rows)!=799:
        raise ValueError('F manifest expected 799 candidates after official exclusions')
    return rows


def estimate(rows):
    if not rows: return None
    groups={}
    for r in rows:
        if np.isfinite(r['trial_mu']): groups.setdefault(r['action'],[]).append(r)
    if not groups:return None
    return float(np.median([np.median([r['trial_mu'] for r in val]) for val in groups.values()]))


def paired_bootstrap(groups):
    # Within F, the four pairs were selected as complete geometric mirrors.
    # Preserve this dependence while drawing independent repeats within each action.
    rng=np.random.default_rng(SEED)
    values={k:np.asarray([r['trial_mu'] for r in group]) for k,group in groups.items()}
    keys_by_mirror={}
    for action,group in groups.items():
        key=round(abs(group[0]['t_rad']),3)
        keys_by_mirror.setdefault(key,[]).append(action)
    pairs=list(keys_by_mirror.values())
    if not pairs:return [None,None]
    stats=[]
    for _ in range(2000):
        medians=[]
        for i in rng.integers(len(pairs),size=len(pairs)):
            for act in pairs[i]:
                v=values[act]
                medians.append(np.median(v[rng.integers(len(v),size=len(v))]))
        stats.append(np.median(medians))
    return np.quantile(stats,[.025,.975]).tolist()


def evidence_plot(path,record,noise,groups,summary,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    g=geometry(prep(path),11)
    _,_,(fn,ft,slip,contact,cutoff)=slip_segments(g,noise,DEFAULT)
    fig,ax=plt.subplots(3,1,figsize=(8,7.4),constrained_layout=True,gridspec_kw={'height_ratios':[1,1,1.3]})
    for a in ax[:2]:
        a.fill_between(g['t'],0,1,where=slip,transform=a.get_xaxis_transform(),
                       step='mid',color='#c5eadd',alpha=.95)
        a.set_xlim(g['t'][0],g['t'][-1]);a.grid(axis='y',alpha=.16)
    ax[0].plot(g['t'],fn,label='Normal',color='#19676b');ax[0].plot(g['t'],ft,label='Tangential',color='#ad590b')
    ax[0].set_ylabel('Reaction force (N)');ax[0].legend(loc='upper right',ncol=2)
    ax[0].set_title(f"Measured sliding | {record['action']}, repeat {record['rep']:04d}",loc='left',fontweight='bold')
    ax[1].plot(g['t'],g['vrel'],color='#32415d'); ax[1].axhline(cutoff,ls=':',color='gray'); ax[1].axhline(-cutoff,ls=':',color='gray')
    ax[1].set_ylabel('Relative speed (mm/s)');ax[1].set_xlabel('Time from common record start (s) | green = sustained contact sliding')
    actions=sorted(groups)
    vals=[[r['trial_mu'] for r in groups[a]] for a in actions]
    ax[2].boxplot(vals,showfliers=False,orientation='horizontal',tick_labels=actions)
    ax[2].axvline(.25,ls='--',color='#19676b',label='Tilt reference 0.25')
    ax[2].axvline(.50,ls=':',color='#a35832',label='Legacy endpoint fit 0.50')
    ax[2].set_xlabel('Trial median |tangential force| / normal force');ax[2].legend(loc='best',fontsize=8)
    ax[2].grid(axis='x',alpha=.2)
    fig.savefig(out/'friction_evidence.png',dpi=180);plt.close(fig)
    write_csv(out/'evidence_trace.csv',[dict(time_s=t,Fn_N=n,Ft_N=f,relative_tangent_mm_s=v,accepted_sliding=int(s),eligible_contact=int(c))
        for t,n,f,v,s,c in zip(g['t'],fn,ft,g['vrel'],slip,contact)])


def run(args):
    legacy=[]
    for p in sorted(args.legacy.glob('*.json')):
        if re.search(r'_s=0\.(200_t=0\.700|800_t=-0\.700|500_t=-?0\.400)_rep=(0007|0047|0087)\.json$',p.name): legacy.append(p)
    if len(legacy)!=12:
        raise ValueError('provide directory of 12 historical B calibration traces; do not use F for noise')
    noise=get_noise(legacy)
    if args.noise_only:
        print(json.dumps(noise));return
    rows=read_f_paths(args.manifest,args.raw)
    out=args.out;out.mkdir(parents=True,exist_ok=True)
    missing=[p for *_,p in rows if not p.exists()]
    if missing: raise FileNotFoundError(f'{len(missing)}/799 F inputs missing; no partial study will be reported')
    all_rows={k:[] for k in VARIATIONS}; all_seg=[]; excluded=[]
    for action,s,t,rep,path in rows:
        base=dict(action=action,s=s,t_rad=t,rep=rep)
        try:
            pre=prep(path)
        except (ValueError,TypeError,KeyError) as e:
            excluded.append(dict(**base,reason=str(e)));continue
        geos={w:geometry(pre,w) for w in (7,11,15)}
        for variation,override in VARIATIONS.items():
            cfg={**DEFAULT,**override}
            row,segs,_=slip_segments(geos[cfg['window']],noise['speed_sigma_mm_s'],cfg)
            all_rows[variation].append({**base,**row})
            if variation=='primary':
                all_seg.extend(dict(**base,**seg) for seg in segs)
    write_csv(out/'excluded.csv',excluded);write_csv(out/'trials.csv',all_rows['primary']);write_csv(out/'segments.csv',all_seg)
    primary=all_rows['primary']
    by_action={}; subsets={}
    for r in primary:
        by_action.setdefault(r['action'],[]).append(r)
        if np.isfinite(r['trial_mu']):subsets.setdefault(r['action'],[]).append(r)
    mu=estimate(primary)
    ci=paired_bootstrap(subsets)
    sens={k:estimate(v) for k,v in all_rows.items()}
    write_csv(out/'sensitivity.csv',[{'setting':k,'estimate':v,'trials_with_slip':sum(np.isfinite(r['trial_mu']) for r in all_rows[k])} for k,v in sens.items()])
    group_detail=[]
    for act,rs in by_action.items():
        accepted=subsets.get(act,[]);sg=[q for q in all_seg if q['action']==act]
        slopes=[x['median_Fn_N'] for x in sg];forces=[x['median_abs_Ft_N'] for x in sg]
        slope=intercept=None
        if len(set(slopes))>=2:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore'); fit=theilslopes(forces,slopes);slope=float(fit.slope);intercept=float(fit.intercept)
        group_detail.append(dict(action=act,eligible_trials=len(rs),slip_trials=len(accepted),
                median_friction=(float(np.median([r['trial_mu'] for r in accepted])) if accepted else None),
                positive_slip_segments=sum(q['slip_sign']>0 for q in sg),negative_slip_segments=sum(q['slip_sign']<0 for q in sg),
                median_opposition=(float(np.median([q['opposition_fraction'] for q in sg])) if sg else None),
                theil_sen_abs_Ft_on_Fn_slope=slope,intercept_N=intercept,
                Fn_segment_q10=(float(np.quantile(slopes,.1)) if slopes else None),Fn_segment_q90=(float(np.quantile(slopes,.9)) if slopes else None)))
    write_csv(out/'actions.csv',group_detail)
    supported={a for a,r in subsets.items() if len(r)>=20}
    directions={sign:len({q['action'] for q in all_seg if q['action'] in supported and q['slip_sign']==sign}) for sign in (-1,1)}
    frame_opp=(sum(q['frames']*q['opposition_fraction'] for q in all_seg)/sum(q['frames'] for q in all_seg)) if all_seg else None
    criteria={'at_least_six_supported_actions':len(supported)>=6,'both_slip_directions_in_two_supported_actions':min(directions.values())>=2,
              'opposition_fraction_at_least_0.80':(frame_opp is not None and frame_opp>=.80),'interval_width_at_most_0.15':(ci[0] is not None and ci[1]-ci[0]<=.15),
              'sensitivity_within_0.075':(mu is not None and all(x is not None and abs(x-mu)<=.075 for x in sens.values()))}
    criteria={key:bool(value) for key,value in criteria.items()}
    passes=all(criteria.values())
    summary=dict(official_eligible_F=799,additional_QC_exclusions=len(excluded),trials_with_slip=sum(map(len,subsets.values())),sliding_segments=len(all_seg),
                 supported_conditions=len(supported),actions_by_slip_direction=directions,clock_grid_s=DT,legacy_noise=noise,estimate=mu,
                 interval_95=ci,interval_method='2000 four-mirror-pair bootstrap draws; resample trials within each selected action',
                 statistic='median action median of trial median of segment median |Ft|/Fn',opposition_fraction=frame_opp,
                 identification_conditions=criteria,identified=passes,fixed_tip_mu=round(mu,6) if passes else .25,
                 fixed_source='independent F slip estimate' if passes else 'published tilt reference; F estimate failed prespecified identification gates')
    if subsets:
        use=min((r for rs in subsets.values() for r in rs),key=lambda r:(abs(r['trial_mu']-mu),r['action'],r['rep']))
        summary['representative_action']=use['action'];summary['representative_repeat']=use['rep']
        path=next(p for act,s,t,rep,p in rows if (act,rep)==(use['action'],use['rep']))
        evidence_plot(path,use,noise['speed_sigma_mm_s'],subsets,summary,out)
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    (out/'fixed_tip.json').write_text(json.dumps({key:summary[key] for key in ('fixed_tip_mu','fixed_source','identified','identification_conditions')},indent=2))
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--raw',type=Path,required=True)
    parser.add_argument('--legacy',type=Path,required=True,help='historical B calibration-only JSONs (can be the same raw root)')
    parser.add_argument('--out',type=Path,default=Path('results/friction'))
    parser.add_argument('--noise-only',action='store_true')
    run(parser.parse_args())

"""Paired, condition-balanced summaries of frozen pushing model comparisons.

An action means a unique combination of edge contact point s and pushing angle t.
The signed angle and lateral measurements refer to the initial pushed-edge frame.
Run only after the requested split has been scored and authorized for analysis.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SEED = 20261205
NBOOT = 2000
COLORS = {'measured':'#21665f', 'box':'#315c95', 'selected':'#a4492c'}
INDICATORS = ['TP','FP','FN','TN']
BASE = INDICATORS + [
    'loss','force_rmse','endpoint_position_mm','endpoint_angle_deg',
    'yaw_signed_bias_deg','lateral_signed_bias_mm',
    'yaw_amplitude_bias_deg','lateral_amplitude_bias_mm',
    'yaw_abs_error_deg','lateral_abs_error_mm','advance_signed_bias_mm',
]
RATES = ['false_pass_share','missed_success_share','sim_pass_share','real_pass_share','error_share']
METRICS = BASE + RATES
KEY = ['s','t_rad']
ARMS = ['variant','arm']


def make_features(df):
    d = df.copy()
    if d.duplicated(['file',*ARMS]).any():
        raise ValueError('Duplicate observations in the same model arm')
    d['loss'] = d.lateral_yaw_loss
    d['force_rmse'] = d.force_vec_rmse_N
    for axis, unit in [('yaw','deg'), ('lateral','mm'), ('advance','mm')]:
        real, sim = d[f'real_{axis}_{unit}'], d[f'sim_{axis}_{unit}']
        delta = sim - real
        if axis=='yaw':
            delta = (delta + 180) % 360 - 180
        d[f'{axis}_signed_bias_{unit}'] = delta
        if axis!='advance':
            d[f'{axis}_amplitude_bias_{unit}'] = np.abs(sim) - np.abs(real)
            d[f'{axis}_abs_error_{unit}'] = np.abs(delta)
    for code in INDICATORS:
        d[code] = (d.label == code).astype(int)
    if not (d[INDICATORS].sum(axis=1)==1).all():
        raise ValueError('Unknown placement label')
    if not np.isfinite(d[BASE].to_numpy(dtype=float)).all():
        raise ValueError('Nonfinite endpoint or force scores, inspect QC before summarizing')
    return d


def derive_rates(values):
    tp,fp,fn,tn = (values[...,i] for i in range(4))
    with np.errstate(divide='ignore',invalid='ignore'):
        extra = np.stack((fp/(tp+fp),fn/(tp+fn),tp+fp,tp+fn,fp+fn),axis=-1)
    return np.concatenate((values,extra),axis=-1)


def paired_blocks(groups,split):
    """C/D have complete geographic mirror pairs, E's incomplete pairs stay single."""
    if split=='E':
        return [[key] for key in groups]
    blocks = {}
    for key in groups:
        s,t = key
        mirror=(round(1-s,6),round(-t,6))
        if mirror not in groups:raise ValueError(f'Missing mirror split {split}: {key}')
        owner=min(key,mirror)
        blocks.setdefault(owner,[]).append(key)
    if len(blocks)!=6 or any(len(b)!=2 for b in blocks.values()):
        raise ValueError('Expected six complete mirror pairs.')
    return [blocks[k] for k in sorted(blocks)]


def organize(d):
    models=sorted({tuple(v) for v in d[ARMS].itertuples(index=False,name=None)})
    groups={}
    for (s,t),g in d.groupby(KEY,sort=True):
        sequence=None
        measures=[]
        for variant,arm in models:
            chunk=g[(g.variant==variant)&(g.arm==arm)].sort_values('file')
            ids=chunk.file.to_numpy()
            if sequence is None:sequence=ids
            if len(ids)==0 or not np.array_equal(sequence,ids):
                raise ValueError('Trial matching differs between model arms.')
            measures.append(chunk[BASE].to_numpy(dtype=float))
        groups[(round(s,6),round(t,6))]=np.stack(measures,axis=1)
    return models,groups


def bootstrap(groups,blocks):
    """Each selected occurrence draws repeats independently within the same action.

    A row receives exactly the same weight for all models, both when selecting
    mirror pairs and when resampling the repeats of a condition.
    """
    example=next(iter(groups.values()))
    rng=np.random.default_rng(SEED)
    sample=rng.integers(len(blocks),size=(NBOOT,len(blocks)))
    out=np.zeros((NBOOT,*example.shape[1:]))
    for block_id,group_keys in enumerate(blocks):
        replications,_=np.nonzero(sample==block_id)
        for key in group_keys:
            values=groups[key]
            if len(replications)==0:continue
            n=len(values)
            multiplicity=rng.multinomial(n, np.full(n,1/n),size=len(replications))
            means=(multiplicity @ values.reshape(n,-1)/n).reshape(-1,*values.shape[1:])
            np.add.at(out,replications, means/len(group_keys)/len(blocks))
    return derive_rates(out)


def intervals(values):
    result=[]
    for column in values.T:
        finite=column[np.isfinite(column)]
        bounds=np.quantile(finite,[.025,.975]) if finite.size else (np.nan,np.nan)
        result.append((float(bounds[0]),float(bounds[1]),int(len(finite))))
    return result


def view_id(model):
    return '/'.join(model)


def paired_stats(models,groups,blocks,split):
    means=np.stack([g.mean(axis=0) for g in groups.values()])
    point=derive_rates(means.mean(axis=0))
    jack=np.stack([derive_rates(np.delete(means,k,axis=0).mean(axis=0)) for k in range(len(groups))])
    draws=bootstrap(groups,blocks)
    raw_cells=sum((g[:,:,:4].sum(axis=0) for g in groups.values()))
    rows=[]
    for i,model in enumerate(models):
        entry={'split':split,'model':view_id(model),'conditions':len(groups),'blocks':len(blocks),
               'n':sum(len(v) for v in groups.values()),
               'raw_counts':{k:int(v) for k,v in zip(INDICATORS,raw_cells[i],strict=True)}}
        metrics={}
        for k,(name,(lo,hi,valid)) in enumerate(zip(METRICS,intervals(draws[:,i]),strict=True)):
            j=jack[:,i,k];j=j[np.isfinite(j)]
            metrics[name]={'point':point[i,k],'ci_low':lo,'ci_high':hi,'valid_draws':valid,
                           'leave_one_condition_low':j.min() if j.size else None,
                           'leave_one_condition_high':j.max() if j.size else None}
        entry['metrics']=metrics
        rows.append(entry)
    # Preregistered deployment variants vs box. Also report parameter fit vs
    # legacy baseline and within-model common versus structural comparisons.
    pairs=set()
    for i,(v,a) in enumerate(models):
        if a in ('deploy','common','Bfit') and v!='box' and ('box',a) in models:
            pairs.add((i,models.index(('box',a))))
        if a=='Bfit':pairs.add((i,models.index((v,'deploy'))))
        if v=='box' and a in ('legacy50','deploy','default'):
            pairs.add((i,models.index(('box','legacy25'))))
    contrasts=[]
    for i,j in sorted(pairs):
        difference=draws[:,i]-draws[:,j]
        for k,(name,(lo,hi,usable)) in enumerate(zip(METRICS,intervals(difference),strict=True)):
            jj=jack[:,i,k]-jack[:,j,k];jj=jj[np.isfinite(jj)]
            contrasts.append({'split':split,'model':view_id(models[i]),'reference':view_id(models[j]),
                              'metric':name,'paired_delta':point[i,k]-point[j,k],'ci_low':lo,
                              'ci_high':hi,'valid_draws':usable,'leave_one_condition_low':jj.min() if jj.size else None,
                              'leave_one_condition_high':jj.max() if jj.size else None})
    return rows,contrasts


def by_condition(d):
    records=[]
    for (variant,arm,s,t),g in d.groupby([*ARMS,*KEY],sort=True):
        out=dict(variant=variant,arm=arm,s=s,t_rad=t,n=len(g))
        out.update({k:int(g[k].sum()) for k in INDICATORS})
        rates=derive_rates(g[BASE].mean().to_numpy())
        out.update({k:v for k,v in zip(METRICS[4:],rates[4:],strict=True)})
        for source in ('real','sim'):
            for var,unit in [('advance','mm'),('yaw','deg'),('lateral','mm')]:
                values=g[f'{source}_{var}_{unit}']
                out[f'{source}_{var}_mean_{unit}']=values.mean()
                out[f'{source}_{var}_absmean_{unit}']=values.abs().mean()
                out[f'{source}_{var}_sd_{unit}']=values.std(ddof=1)
        for k in ('floor_mu','tip_mu'):
            if g[k].nunique()!=1:raise ValueError(f'{k} varied in an arm')
            out[k]=float(g[k].iloc[0])
        records.append(out)
    return pd.DataFrame(records)


def tolerance(d):
    records=[]
    for factor in (.9,1.,1.1):
        for (v,a),g in d.groupby(ARMS,sort=True):
            def passed(prefix):
                return ((g[f'{prefix}_advance_mm']>=6) &
                        (g[f'{prefix}_lateral_mm'].abs()<=2*factor) &
                        (g[f'{prefix}_yaw_deg'].abs()<=3*factor))
            real,sim=passed('real'),passed('sim')
            groups=g[KEY].copy()
            for code,flag in zip(INDICATORS,[real&sim,~real&sim,real&~sim,~real&~sim],strict=True):
                groups[code]=flag.astype(int)
            if factor==1. and not (groups[INDICATORS].to_numpy()==g[INDICATORS].to_numpy()).all():
                raise ValueError('Endpoint tolerances disagree with saved labels')
            means=groups.groupby(KEY)[INDICATORS].mean().mean()
            rates=derive_rates(means.to_numpy())[-len(RATES):]
            records.append(dict(variant=v,arm=a,tolerance_multiplier=factor,
                                **{k:int(groups[k].sum()) for k in INDICATORS},
                                **dict(zip(RATES,rates,strict=True))))
    return pd.DataFrame(records)


def scatter_intervals(d):
    """Within each fixed condition, estimate simulated minus measured spread.

    Resample matched repetitions, retaining the same weights across all model arms.
    SD uses the sample estimator, and intervals characterize that cell only.
    """
    rows=[]
    for (s,t),g in d.groupby(KEY,sort=True):
        files=sorted(set(g.file));n=len(files)
        if n<2:continue
        rng=np.random.default_rng(np.random.SeedSequence([SEED,round(s*10),round((t+2)*10)]))
        weights=rng.multinomial(n,np.full(n,1/n),size=NBOOT)
        for (v,a),arm in g.groupby(ARMS,sort=True):
            ordered=arm.set_index('file').loc[files]
            cols=['real_yaw_deg','sim_yaw_deg','real_lateral_mm','sim_lateral_mm']
            x=ordered[cols].to_numpy()
            avg=weights@x/n
            sd=np.sqrt(np.maximum(0,(weights@(x*x)-n*avg**2)/(n-1)))
            for ncol,(axis,unit) in enumerate([('yaw','deg'),('lateral','mm')]):
                i=ncol*2
                difference=sd[:,i+1]-sd[:,i]
                lo,hi=np.quantile(difference,[.025,.975])
                rows.append(dict(s=s,t_rad=t,variant=v,arm=a,n=n,metric=f'{axis}_sd_difference_{unit}',
                                 point=x[:,i+1].std(ddof=1)-x[:,i].std(ddof=1),
                                 ci_low=lo,ci_high=hi,valid_draws=len(difference)))
    return pd.DataFrame(rows)


def gate_diagnostics(d):
    """Which tolerance(s) triggered each error or physically discordant rejection."""
    frame=d[[*ARMS,*KEY,'rep','file','label']].copy()
    for prefix in ('real','sim'):
        margins=np.column_stack((d[prefix+'_advance_mm']-6,2-d[prefix+'_lateral_mm'].abs(),
                                3-d[prefix+'_yaw_deg'].abs()))
        columns=['advance','lateral','yaw']
        frame[prefix+'_failed_gates']=['|'.join(c for c,val in zip(columns,row,strict=True) if val<0) or 'pass'
                                      for row in margins]
        for j,(col,unit) in enumerate(zip(columns,['mm','mm','deg'],strict=True)):
            frame[prefix+'_'+col+'_margin_'+unit]=margins[:,j]
    kinds=[]
    for code,r,p in zip(frame.label,frame.real_failed_gates,frame.sim_failed_gates,strict=True):
        if code=='TN':
            common=set(r.split('|')) & set(p.split('|'))
            kinds.append('rejected; no shared violated gate' if not common else
                         ('rejected; matching violated gates' if r==p else 'rejected; partially shared gates'))
        else:kinds.append({'TP':'true pass','FP':'false pass','FN':'false reject'}[code])
    frame['gate_diagnosis']=kinds
    counts=frame.groupby([*ARMS,'label','gate_diagnosis','real_failed_gates','sim_failed_gates'],
                          as_index=False).size().rename(columns={'size':'n'})
    return frame,counts


def clean_json(obj):
    if isinstance(obj,dict):return {str(k):clean_json(v) for k,v in obj.items()}
    if isinstance(obj,(list,tuple)):return [clean_json(v) for v in obj]
    if isinstance(obj,(float,np.floating)):return float(obj) if np.isfinite(obj) else None
    if isinstance(obj,np.integer):return int(obj)
    return obj


def panel_figure(by,split,winner,dest):
    deployed=by[by.arm=='deploy'].sort_values(KEY)
    boxes=deployed[deployed.variant=='box'].reset_index(drop=True)
    selected=deployed[deployed.variant==winner].reset_index(drop=True)
    if len(boxes)!=len(selected):raise ValueError('Cannot compare deployment arms on panels')
    distinct=winner!='box'
    fig,axes=plt.subplots(1,3,figsize=(11.2,6.1),sharey=True,
                          gridspec_kw={'width_ratios':[1.25,1.15,.85]})
    fig.subplots_adjust(left=.155,right=.975,bottom=.15,top=.81,wspace=.19)
    y=np.arange(len(boxes));nn=len(y)
    layers=[('real',boxes,'Recorded',COLORS['measured'],'o',.22),
            ('sim',boxes,'Box support',COLORS['box'],'s',0.0)]
    if distinct:layers.append(('sim',selected,{'grid':'Grid support','grid_noslip':'Grid + NoSlip',
                                                'box_noslip':'Box + NoSlip'}[winner],COLORS['selected'],'D',-.22))
    if not distinct:layers=[(*layer[:-1],.12 if j==0 else -.12) for j,layer in enumerate(layers)]
    for ax,var,unit in zip(axes[:2],['yaw','lateral'],['deg','mm'],strict=True):
        for pre,group,tag,color,mark,off in layers:
            mean=group[f'{pre}_{var}_mean_{unit}'].to_numpy()
            sd=group[f'{pre}_{var}_sd_{unit}'].to_numpy()
            ax.errorbar(mean,y+off,xerr=sd,fmt=mark,ms=4,color=color,ecolor=color,
                        lw=1.15,alpha=.96,capsize=0,label=tag)
        ax.axvline(0,color='#b5c1be',lw=.8)
        xlimit=3 if var=='yaw' else 2
        ax.axvspan(-xlimit,xlimit,color='#edf3f0',zorder=-4)
        ax.set_xlabel('Yaw change (deg)' if var=='yaw' else 'Lateral displacement (mm)')
    for pre,group,tag,color,mark,off in layers:
        values=group['real_pass_share' if pre=='real' else 'sim_pass_share'].to_numpy()*100
        axes[2].plot(values,y+off,mark,ms=4,color=color,linestyle='none',label=tag)
    axes[2].set(xlabel='Pass rate (%)',xlim=(-5,105),xticks=[0,50,100])
    for ax in axes:
        for i in range(nn-1):ax.axhline(i+.5,color='#eff2f1',lw=.75,zorder=-8)
        ax.spines[['top','right','left']].set_visible(False)
        ax.tick_params(axis='y',length=0,labelsize=9)
    axes[0].set_yticks(y,[f'{r.s:.1f}    {r.t_rad:+.1f}' for r in boxes.itertuples()])
    axes[0].set_ylim(nn-.5,-.5)
    fig.text(.025,.852,'s       t (rad)',size=9,weight='bold',color='#374c4b')
    fig.suptitle(f'{dict(C="Model comparison",D="Independent confirmation",E="New repeats") [split]} across {nn} pushing conditions',x=.025,y=.975,ha='left',size=17,weight='bold',color='#173a3b')
    fig.text(.025,.910,'Points show condition means. Whiskers cover one within-condition standard deviation. Shading marks endpoint tolerances.',size=9.3,color='#445956')
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,ncols=len(labels),loc='lower center',bbox_to_anchor=(.5,.018),frameon=False)
    fig.savefig(dest,dpi=195,facecolor='white')
    plt.close(fig)


def run(split,root):
    d=make_features(pd.read_csv(root/f'scores_{split}.csv'))
    if set(d.split)!={split}:raise ValueError('Unexpected split in trial results')
    models,groups=organize(d);blocks=paired_blocks(groups,split)
    estimates,contrasts=paired_stats(models,groups,blocks,split)
    by=by_condition(d)
    if split=='D':
        winner=json.loads((root/'c_lock.json').read_text())['winner']
    else:
        losses=by[by.arm=='deploy'].groupby('variant').loss.mean()
        priority=['box','box_noslip','grid','grid_noslip']
        winner=next(v for v in priority if v in losses and losses[v]<=losses.min()+1e-12)
    out=root/'analysis';out.mkdir(parents=True,exist_ok=True)
    figures=root/'figures';figures.mkdir(exist_ok=True)
    by.to_csv(out/f'conditions_{split}.csv',index=False)
    scatter_intervals(d).to_csv(out/f'spread_{split}.csv',index=False)
    details,gates=gate_diagnostics(d)
    details.to_csv(out/f'gate_audit_{split}.csv',index=False)
    gates.to_csv(out/f'gate_counts_{split}.csv',index=False)
    tol=tolerance(d);tol.to_csv(out/f'tolerance_{split}.csv',index=False)
    pd.DataFrame(contrasts).to_csv(out/f'paired_contrasts_{split}.csv',index=False)
    summary={'split':split,'bootstrap':{'replicates':NBOOT,'seed':SEED,'blocks':blocks,
              'estimand':'equal condition weights; mirrored outer blocks for C/D, independent conditions for E; resampled trial IDs paired across models',
              'interval':'percentile stability interval over chosen conditions and their repeats; selected finite designs, not all actions'},
              'model_shown':winner,'estimates':estimates}
    (out/f'summary_{split}.json').write_text(json.dumps(clean_json(summary),indent=2,allow_nan=False)+'\n')
    panel_figure(by,split,winner,figures/f'conditions_{split}.png')
    print(f'{split}: {len(groups)} conditions; {len(d)} trial-model rows; {len(models)} arms: {out}')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--split',choices=['E','C','D'],required=True)
    p.add_argument('--results-root',type=Path,default=HERE/'results')
    args=p.parse_args()
    run(args.split,args.results_root)

"""Build the portable final-confirmation explorer after the locked D evaluation."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from replay import edge_frame
from simrun import load_record, placement, score

HERE=Path(__file__).resolve().parent
KEYS=['advance_mm','lateral_mm','yaw_deg']


def choose(d, preferred, fallback,used):
    for category in [preferred,fallback,*('FP','FN','TN','TP')]:
        group=d[(d.label==category)&(~d.file.isin(used))].copy()
        if len(group):
            allclass=d[d.label==category]
            median=float(allclass.lateral_yaw_loss.median())
            group['distance_to_median']=abs(group.lateral_yaw_loss-median)
            row=group.sort_values(['distance_to_median','file']).iloc[0]
            return row,median
    raise ValueError('Two distinct case records are required.')


def replay(row,old,raw):
    rec,qc=load_record(raw/row.file)
    measured=rec['ob']
    poses=[measured];forces=[rec['f']]
    for setting in (row,old):
        _,pose,force=score(rec,placement(measured),setting.variant,
                           float(setting.floor_mu),float(setting.tip_mu),trace=True)
        poses.append(pose);forces.append(force)
    idx=np.unique(np.r_[np.arange(0,len(measured),20),len(measured)-1])
    traces=[]
    for p,f in zip(poses,forces,strict=True):
        trace,_,_=edge_frame(p)
        traces.append(np.column_stack([trace,np.linalg.norm(f,axis=1)])[idx].round(5).tolist())
    _,_,origin=edge_frame(measured)
    xy=(rec['tip']-origin[:2])*1000
    c,s=np.cos(origin[2]),np.sin(origin[2])
    tip=np.column_stack([s*xy[:,0]-c*xy[:,1], c*xy[:,0]+s*xy[:,1]])
    return {'time': (idx*.001).round(5).tolist(), 'series':traces,'tip':tip[idx].round(3).tolist()}


def decision_figure(summary, winner, path):
    """Show why the number of false passes needs its release denominator."""
    from matplotlib.lines import Line2D
    pairs=[('box/deploy','Four-corner box','#315c95','s'),
           (winner+'/deploy','Locked '+{'box':'box','grid':'grid','box_noslip':'box + NoSlip',
                                        'grid_noslip':'grid + NoSlip'}[winner],'#a4492c','D')]
    if winner=='box':pairs=pairs[:1]
    fig,ax=plt.subplots(figsize=(8,4.2))
    fig.subplots_adjust(left=.30,right=.95,top=.75,bottom=.22)
    y_names=['Fraction of trials released','Failure among released trials','Rejection of real successes']
    for j,key in enumerate(['sim_pass_share','false_pass_share','missed_success_share']):
        for i,(ident,name,color,symbol) in enumerate(pairs):
            arm=next(v for v in summary['estimates'] if v['model']==ident)
            est=arm['metrics'][key]
            if est['point'] is None:continue
            val=100*est['point'];yy=j+(.13 if i==0 else -.13)
            if est['ci_low'] is not None:
                ax.plot([100*est['ci_low'],100*est['ci_high']],[yy,yy],color=color,lw=1.5)
            ax.scatter(val,yy,marker=symbol,s=42,color=color,zorder=3)
    ax.set_yticks(range(3),y_names);ax.set_xlim(-2,102);ax.set_ylim(2.5,-.5)
    ax.set_xlabel('Condition-balanced proportion (%)')
    ax.tick_params(axis='y',length=0);ax.spines[['left','top','right']].set_visible(False)
    ax.grid(axis='x',color='#dfe6e2',lw=.8);ax.set_axisbelow(True)
    fig.text(.04,.93,'What the locked model would release',size=17,weight='bold',color='#193d3b')
    fig.text(.04,.856,'Final confirmation (D). Both support models use the same measured-data friction settings.',size=10,color='#4c605d')
    fig.legend(handles=[Line2D([0],[0],marker=m,color=c,label=n,lw=1.5) for _,n,c,m in pairs],
               loc='lower center',bbox_to_anchor=(.50,.047),ncol=len(pairs),frameon=False)
    fig.text(.04,.015,'Whiskers: paired two-level 95% resampling intervals across six mirror pairs and their repeated trials.',size=8,color='#4c605d')
    fig.savefig(path,dpi=180,facecolor='white');plt.close(fig)


def build(results,raw,out):
    d=pd.read_csv(results/'scores_D.csv')
    winner=json.loads((results/'c_lock.json').read_text())['winner']
    pred=d[(d.variant==winner)&(d.arm=='deploy')].set_index('file',drop=False).sort_index()
    old=d[(d.variant=='box')&(d.arm=='legacy25')].set_index('file',drop=False).loc[pred.index]
    if not pred.index.is_unique or not old.index.is_unique or len(pred)!=len(old):
        raise ValueError('Confirmation records are not paired by filename.')
    records=[]
    for key,p in pred.iterrows():
        o=old.loc[key]
        endpoints=[]
        for r,prefix in [(p,'real'),(p,'sim'),(o,'sim')]:
            endpoints.append([float(r[f'{prefix}_{k}']) for k in KEYS])
        if not np.allclose(endpoints[0],[o[f'real_{k}'] for k in KEYS],rtol=0,atol=1e-12):
            raise ValueError(f'Measured values differ: {key}')
        records.append([key,float(p.s),float(p.t_rad),int(p.rep),p.label,o.label,
                        *[round(v,5) for vals in endpoints for v in vals],
                        round(p.lateral_yaw_loss,6),round(o.lateral_yaw_loss,6),
                        round(p.force_vec_rmse_N,5),round(o.force_vec_rmse_N,5)])
    columns=['file','s','t_rad','rep','locked_label','historical_label']
    for src in ['measured','locked','historical']:
        columns.extend(src+'_'+k for k in KEYS)
    columns+=['locked_loss','historical_loss','locked_force_rmse_N','historical_force_rmse_N']
    seen=[];examples=[]
    flat=pred.reset_index(drop=True)
    for wanted,fallback in [('FP','TN'),('FN','TP')]:
        row,med=choose(flat,wanted,fallback,seen)
        seen.append(row.file)
        examples.append(dict(wanted=wanted,label=row.label,file=row.file,
                             class_median=med,**replay(row,old.loc[row.file],raw)))
    p0=pred.iloc[0];o0=old.iloc[0]
    summary=json.loads((results/'analysis'/'summary_D.json').read_text())
    stats=next(v for v in summary['estimates'] if v['model']==winner+'/deploy')
    snapshot={'winner':winner,'floor':p0.floor_mu,'tip':p0.tip_mu,'oldfloor':o0.floor_mu,'oldtip':o0.tip_mu,
              'cases':examples,'columns':columns,'rows':records,'main':stats,'n_conditions':len(pred.groupby(['s','t_rad'])),
              'source':'https://mcube.mit.edu/push-dataset/'}
    template=(HERE/'assets'/'confirmation_explorer_template.html').read_text(encoding='utf-8')
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(template.replace('__DATA__',json.dumps(snapshot,separators=(',',':'),allow_nan=False)),encoding='utf-8')
    decision_figure(summary,winner,out.with_name('decision_tradeoff.png'))
    print(f'{len(records)} final paired records, {winner}; '+str([(e["label"],e["file"]) for e in examples]))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results-root',type=Path,default=HERE/'results')
    p.add_argument('--raw-dir',type=Path,required=True)
    p.add_argument('--out',type=Path,default=HERE/'results'/'figures'/'confirmation_explorer.html')
    a=p.parse_args()
    build(a.results_root,a.raw_dir,a.out)

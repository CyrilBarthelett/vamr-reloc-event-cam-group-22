"""Pipeline step 6: make the tables and figures that compare the methods.

WHAT IT DOES
`analyze(root, comparison)` reads config/comparisons/<name>.yaml, which lists the runs to
compare, loads and checks them (analysis.py) and saves:
  metrics.csv       recall and median errors
  paired.csv        comparison of two methods, query by query
  failures.csv      queries that missed the strictest limit
  diagnostics.csv   typical numbers of features and matches, and computing times
  conditions.csv    conditions of every run
  provenance.json   full description of every run
  recall            bar chart of the recall
  cdf               share of queries below each error
  trajectory        error along the recording
  runtime           computing time of each part
Figures are saved as PNG and PDF. Map statistics and the E2VID computing time are added if
those artifacts are available.

INPUT   finished localization artifacts; no GPU needed
OUTPUT  artifacts/<scene>/analysis/<fingerprint>/

`discover(root, scene)` lists all valid finished runs of a scene, which helps when writing
a new comparison file.
RUN IT WITH  scripts/analyze_results.py
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from .analysis import load_run, compatibility, metrics, paired, STAGES
from .artifacts import ArtifactStore,digest
from .config import read_yaml,inside,sha256_file

def discover(root,scene):
    found={}
    for stage in STAGES:
        for p in sorted((Path(root)/scene/stage).glob('*')):
            try: r=load_run(p); found[p.name]=str(p)
            except (ValueError,OSError,KeyError,TypeError): continue
    return found

def analyze(root,comparison='baseline',*,runs_override=None,exported=False,aux=None):
    root=Path(root).resolve(); c=read_yaml(root/'config/comparisons'/f'{comparison}.yaml'); paths=runs_override or c['runs']; runs={k:load_run(inside(root,v) if not runs_override else v,exported=exported) for k,v in paths.items()}; cond=compatibility(runs,c['mode'])
    # Resolve optional upstream metadata by the exact manifest token, not by latest run.
    aux=dict(aux or {})
    if not exported:
        for r in runs.values():
            for stage in ('superpoint_map','e2vid'):
                token=r['spec']['dependencies'].get(stage)
                if not token or token in aux: continue
                for p in (root/'artifacts'/r['spec']['scene']/stage).glob('*'):
                    try:
                        m=json.loads((p/'manifest.json').read_text()); required=['reference_stats.csv','map_summary.json'] if stage=='superpoint_map' else ['reconstruction_manifest.csv']
                        if digest(m)==token and ArtifactStore(root/'artifacts').verify(m['identity'],required): aux[token]={n:p/n for n in required}; break
                    except (OSError,ValueError,KeyError): continue
    spec=dict(scene=c['scene'],stage='analysis',schema=1,mode=c['mode'],runs={k:v['token'] for k,v in runs.items()},order=list(runs),exported=exported,aux={k:{n:sha256_file(p) for n,p in v.items()} for k,v in aux.items()},implementation={n:sha256_file(Path(__file__).with_name(n)) for n in ('analysis.py','analysis_stage.py')})
    store=ArtifactStore(root/('offline_analysis' if exported else 'artifacts')); required=['metrics.csv','conditions.csv','paired.csv','failures.csv','diagnostics.csv','provenance.json','recall.png','recall.pdf','cdf.png','cdf.pdf','trajectory.png','trajectory.pdf','runtime.png','runtime.pdf']
    if store.verify(spec,required): print('Reusing verified analysis'); return store.path(spec)
    out=store.begin(spec); m=metrics(runs); m.to_csv(out/'metrics.csv',index=False); cond.to_csv(out/'conditions.csv'); paired(runs).to_csv(out/'paired.csv',index=False)
    (out/'provenance.json').write_text(json.dumps({k:{'identity':v['spec'],'effective_matcher':'EI-Nexus LightGlue' if v['spec']['stage']=='einexus' else 'SuperPoint LightGlue','note':'Legacy matcher metadata is not the executed matcher'} for k,v in runs.items()},indent=2))
    def save(fig,name):
        for ext in ('png','pdf'): fig.savefig(out/f'{name}.{ext}',bbox_inches='tight',dpi=180)
        plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4)); m[m.rotation=='corrected'].assign(threshold=lambda d:d.threshold_m.astype(str)+'m / '+d.threshold_deg.astype(str)+'°').pivot(index='experiment',columns='threshold',values='recall').reindex(runs).plot.bar(ax=ax); ax.set_ylabel('Recall (all queries)'); ax.set_ylim(0,1.05); save(fig,'recall')
    fig,axs=plt.subplots(1,2,figsize=(10,4)); fig2,axs2=plt.subplots(2,1,figsize=(10,7)); failures=[]; diagnostics=[]; timings=[]
    for label,r in runs.items():
        d=r['data']; q=r['diag']; ok=d.success; t,a=r['spec']['parameters']['evaluation']['recall_thresholds'][0]
        passed=ok&(d.err_t_m<=t)&(d.err_r_deg_corr<=a)
        failures.append(d.loc[~passed,['query_name','frame_id','status','err_t_m','err_r_deg_corr']].assign(experiment=label,scene=r['spec']['scene']))
        for ax,ax2,col in zip(axs,axs2,['err_t_m','err_r_deg_corr']):
            vals=np.sort(d.loc[ok,col]); ax.step(vals,np.arange(1,len(vals)+1)/len(d),label=label); ax.set_xlabel(col); ax.set_ylabel('Fraction of all queries'); ax2.plot(d.frame_id,d[col].where(ok),'.-',label=label); ax2.set_ylabel(col); ax2.set_xlabel('Frame ID (scene-specific)')
        numeric=q.select_dtypes(include='number'); diagnostics.append(dict(experiment=label,**numeric.median().to_dict())); timings.append(dict(experiment=label,**{k:q[k].median() for k in q if k.endswith('_s') and k!='total_s'}))
        token=r['spec']['dependencies'].get('e2vid'); files=aux.get(token,{})
        if 'reconstruction_manifest.csv' in files:
            rec=pd.read_csv(files['reconstruction_manifest.csv']); j=q.merge(rec[['query_name','seconds_elapsed']],on='query_name',validate='one_to_one'); j['illustrative_sum_s']=j.total_s+j.seconds_elapsed; j.to_csv(out/f'e2vid_timing_{r["token"][:12]}.csv',index=False)
    for ax in [*axs,*axs2]: ax.legend(fontsize=8)
    save(fig,'cdf'); save(fig2,'trajectory'); pd.concat(failures).to_csv(out/'failures.csv',index=False); pd.DataFrame(diagnostics).to_csv(out/'diagnostics.csv',index=False)
    fig,ax=plt.subplots(figsize=(9,4)); pd.DataFrame(timings).set_index('experiment').plot.bar(stacked=True,ax=ax); ax.set_ylabel('Sum of stage medians (s)'); save(fig,'runtime')
    for token,files in aux.items():
        if 'reference_stats.csv' in files:
            d=pd.read_csv(files['reference_stats.csv']); d.to_csv(out/f'coverage_{token[:12]}.csv',index=False); fig,ax=plt.subplots(figsize=(10,4)); ax.plot(d.name.str.extract(r'(\d+)')[0].astype(int),d.association_rate,'.-'); ax.set(xlabel='Reference frame ID',ylabel='Association rate'); save(fig,f'coverage_{token[:12]}'); (out/f'map_summary_{token[:12]}.json').write_text(Path(files['map_summary.json']).read_text())
    return store.complete(spec,out,required,resolved_config=c)

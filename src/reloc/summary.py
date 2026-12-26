"""Put the results of all experiments into one table and a set of figures. Needs no GPU.

FUNCTIONS
  collect     reads every experiments/E*/results/<scene>/runs_full.csv and loads the runs
              (load_run checks that they are complete and unchanged)
  table       one row per run: recall, median errors and computing time
  summarize   writes the tables and the figures

READING THE NUMBERS
Rotation errors are the corrected ones. Recall counts all queries of a scene. Every scene has
its own map, so a difference between scenes can also come from the map.
"""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from .analysis import load_run
from .failures import by_token

THRESHOLDS=((.10,3.),(.25,5.),(.50,10.))
NAMES=[f'{100*t:.0f} cm / {a:.0f}°' for t,a in THRESHOLDS]
METHODS={'WP1':'#257de0','WP2':'#f47230','WP3-A':'#00b894'}   # methods shown in the line plots
SHADES=('#0d3f7a','#257de0','#93bff0')                        # strict to loose threshold
SWEEPS={'E02':('WP2: events per window','events (thousands)',1e-3),'E03':('WP2: window length','ms',1),'E07':('WP2: warm-up windows','windows',1),
        'E04':('WP3: window length','ms',1),'E05':('WP3: events per window','events (thousands)',1e-3),'E06':('WP3: window position','',None)}
# Limits of the bins of the robustness plot, chosen by hand.
BINS={'speed_m_s':('Camera speed (m/s)',(0,.5,1,1.5,9)),'turning_deg_s':('Turning speed (°/s)',(0,25,50,100,999)),
      'nearest_map_deg':('Angle to nearest map image (°)',(0,5,10,20,180)),'brightness':('Mean image brightness (0-255)',(0,30,50,70,255))}

def passed(d,t,a): return d.success.astype(bool)&(d.err_t_m<=t)&(d.err_r_deg_corr<=a)

def row(experiment,scene,variant,run,reconstruction_s=np.nan):
    d=run['data']; ok=d.success.astype(bool); r=dict(experiment=experiment,scene=scene,variant=variant,queries=len(d),poses=int(ok.sum()))
    for (t,a),n in zip(THRESHOLDS,NAMES): r[n]=int(passed(d,t,a).sum())
    for (t,a),n in zip(THRESHOLDS,NAMES): r['recall '+n]=round(100*passed(d,t,a).mean(),1)
    r.update(median_cm=round(100*d.loc[ok,'err_t_m'].median(),2),median_deg=round(d.loc[ok,'err_r_deg_corr'].median(),2),localization_s=round(run['diag'].total_s.median(),2),reconstruction_s=reconstruction_s,run=run['path'].name)
    return r

def _load(path):
    r=load_run(path); return {k:r[k] for k in ('path','spec','data','diag')}

def collect(root,workers=8):
    """[(experiment, scene, variant, run)] in the order of the experiments."""
    root=Path(root); items=[]
    for f in sorted((root/'experiments').glob('E*/results/*/runs_full.csv')):
        for label,p in zip(*(pd.read_csv(f,dtype=str)[c] for c in ('label','full'))):
            p=Path(p); scene,variant=label.split(':',1); items.append((f.parents[2].name.split('_')[0],scene,variant,root/'artifacts'/scene/p.parent.name/p.name))
    paths=sorted({i[3] for i in items})      # several experiments share the same run
    with ProcessPoolExecutor(workers) as pool: runs=dict(zip(paths,pool.map(_load,paths)))
    return [(e,s,v,runs[p]) for e,s,v,p in items]

def reconstruction_time(root,run):
    token=run['spec']['dependencies'].get('e2vid')
    if not token: return np.nan
    return round(pd.read_csv(by_token(Path(root)/'artifacts'/run['spec']['scene']/'e2vid',token)/'reconstruction_manifest.csv').seconds_elapsed.median(),2)

def table(root,items): return pd.DataFrame([row(e,s,v,r,reconstruction_time(root,r)) for e,s,v,r in items])

def markdown(t):
    lines=['# All results','','Number of queries localized within each limit (rotation corrected), and median errors.']
    for (e,s),g in t.groupby(['experiment','scene'],sort=False):
        lines+=['',f'## {e}, {s} ({g.queries.iloc[0]} queries)','','| Variant | '+' | '.join(NAMES)+' | Median error | Time per query |','|---|---|---|---|---|---|']
        for r in g.to_dict('records'):
            extra='' if np.isnan(r['reconstruction_s']) else f" + {r['reconstruction_s']:.1f} s reconstruction"
            lines.append(f"| {r['variant']} | "+' | '.join(str(r[n]) for n in NAMES)+f" | {r['median_cm']:.1f} cm, {r['median_deg']:.2f}° | {r['localization_s']:.1f} s{extra} |")
    return '\n'.join(lines)+'\n'

def summarize(root):
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    root=Path(root).resolve(); out=root/'experiments/summary'; items=collect(root); t=table(root,items); out.mkdir(exist_ok=True)
    t.to_csv(out/'all_results.csv',index=False); (out/'all_results.md').write_text(markdown(t),encoding='utf-8')
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.color':'#e4e4e0','grid.linewidth':.6,'axes.axisbelow':True})
    def save(fig,name):
        for ext in ('png','pdf'): fig.savefig(out/f'{name}.{ext}',bbox_inches='tight',dpi=170)
        plt.close(fig)
    base=t[t.experiment=='E01']; scenes=list(base.scene.unique()); runs={(s,v):r for e,s,v,r in items if e=='E01'}
    # 1. All methods on all scenes.
    fig,axs=plt.subplots(1,len(scenes),figsize=(3.3*len(scenes),2.7),sharex=True,squeeze=False)
    for ax,s in zip(axs[0],scenes):
        g=base[base.scene==s]; y=np.arange(len(g))[::-1]
        for n,c,m,shift in zip(NAMES,SHADES,'os^',(.22,0,-.22)): ax.scatter(g['recall '+n],y+shift,color=c,marker=m,s=42,edgecolor='white',lw=.8,label='within '+n,zorder=3)
        ax.set_yticks(y,g.variant); ax.set_xlim(20,103); ax.set_xlabel('Localized queries (%)'); ax.set_title(f'{s} ({g.queries.iloc[0]} queries)',loc='left',fontsize=9)
    fig.legend(*axs[0,0].get_legend_handles_labels(),loc='upper center',ncol=3,frameon=False,bbox_to_anchor=(.5,1.09)); fig.tight_layout(); save(fig,'recall_by_scene')
    # 2. Error curves.
    fig,axs=plt.subplots(2,len(scenes),figsize=(3.3*len(scenes),5),sharey=True,squeeze=False)
    for j,s in enumerate(scenes):
        for v,c in METHODS.items():
            if (s,v) not in runs: continue
            d=runs[s,v]['data']; ok=d.success.astype(bool)
            for ax,x in ((axs[0,j],100*d.err_t_m[ok]),(axs[1,j],d.err_r_deg_corr[ok])): ax.step(np.sort(x),100*np.arange(1,len(x)+1)/len(d),where='post',color=c,lw=2,label=v)
        axs[0,j].set(xscale='log',xlabel='Position error (cm)',xlim=(.3,300)); axs[1,j].set(xscale='log',xlabel='Rotation error (°)',xlim=(.1,180)); axs[0,j].set_title(s,loc='left',fontsize=9)
    for ax in axs[:,0]: ax.set_ylabel('Queries below error (%)')
    fig.legend(*axs[0,0].get_legend_handles_labels(),loc='upper center',ncol=3,frameon=False,bbox_to_anchor=(.5,1.04)); fig.tight_layout(); save(fig,'error_curves')
    # 3. Settings tested in E02 to E07.
    fig,axs=plt.subplots(2,3,figsize=(10,5.2),sharey=True); sweep_scenes=set()
    for ax,(e,(title,unit,scale)) in zip(axs.flat,SWEEPS.items()):
        g=t[t.experiment==e]
        if g.empty: ax.set_visible(False); continue
        sweep_scenes.add(g.scene.iloc[0]); g=g[g.scene==g.scene.iloc[0]]
        if scale is None: x=np.arange(len(g)); ax.set_xticks(x,g.variant); ax.set_xlim(-.5,len(g)-.5)
        else: g=g.assign(x=g.variant.astype(float)*scale).sort_values('x'); x=g.x
        for n,c,m in zip(NAMES,SHADES,'os^'): ax.plot(x,g['recall '+n],color=c,marker=m,ms=6,lw=2 if scale else 0,label='within '+n)
        ax.set_title(f'{e}  {title}',loc='left',fontsize=9); ax.set_xlabel(unit); ax.set_ylim(50,102)
    for ax in axs[:,0]: ax.set_ylabel('Localized queries (%)')
    fig.legend(*axs[0,0].get_legend_handles_labels(),loc='upper center',ncol=3,frameon=False,bbox_to_anchor=(.5,1.05)); fig.tight_layout(); save(fig,'settings')
    # 4. Robustness: needs conditions.csv from analyze_failures.py.
    parts=[]
    for s in scenes:
        f=root/'experiments/E01_baseline_generalization/results'/s/'failures/conditions.csv'
        if not f.is_file(): print('No failure analysis, left out of the robustness plot:',s); continue
        c=pd.read_csv(f).set_index('query_name')
        for v in METHODS:
            d=runs[s,v]['data'].set_index('query_name'); parts.append(c[list(BINS)].assign(scene=s,method=v,ok=passed(d,*THRESHOLDS[1]).reindex(c.index)))
    if parts:
        d=pd.concat(parts); rows=[]; fig,axs=plt.subplots(1,len(BINS),figsize=(3.1*len(BINS),3),sharey=True)
        for ax,(k,(label,edges)) in zip(axs,BINS.items()):
            names=[f'{a:g}–{b:g}' if i<len(edges)-2 else f'over {a:g}' for i,(a,b) in enumerate(zip(edges,edges[1:]))]
            g=d.assign(bin=pd.cut(d[k],edges,labels=names,include_lowest=True)).groupby(['method','bin'],observed=False).ok.agg(['mean','size']).reset_index()
            for v,c in METHODS.items():
                h=g[g.method==v]; ax.plot(range(len(names)),100*h['mean'].astype(float),color=c,marker='o',ms=6,lw=2,label=v)
            n=g[g.method=='WP1']['size']; ax.set_xticks(range(len(names)),[f'{a}\nn={b}' for a,b in zip(names,n)],fontsize=8); ax.set_xlabel(label); ax.set_ylim(0,103); rows.append(g.assign(condition=k))
        axs[0].set_ylabel('Within 25 cm / 5° (%)'); fig.legend(*axs[0].get_legend_handles_labels(),loc='upper center',ncol=3,frameon=False,bbox_to_anchor=(.5,1.1)); fig.tight_layout(); save(fig,'robustness')
        r=pd.concat(rows).rename(columns={'mean':'share_localized','size':'queries'}); r[['condition','bin','method','queries','share_localized']].to_csv(out/'robustness.csv',index=False)
    # 5. Computing time.
    fig,axs=plt.subplots(1,len(scenes),figsize=(3.3*len(scenes),2.5),squeeze=False)
    for ax,s in zip(axs[0],scenes):
        g=base[base.scene==s]; y=np.arange(len(g))[::-1]; e=g.reconstruction_s.fillna(0)
        ax.barh(y,g.localization_s,height=.6,color='#257de0',label='matching and pose'); ax.barh(y,e,left=g.localization_s,height=.6,color='#f47230',label='E2VID reconstruction')
        for a,b in zip(y,g.localization_s+e): ax.text(b,a,f' {b:.1f}',va='center',fontsize=8)
        ax.set_yticks(y,g.variant); ax.grid(axis='y',visible=False); ax.margins(x=.15); ax.set_xlabel('Median time per query (s)'); ax.set_title(s,loc='left',fontsize=9)
    fig.legend(*axs[0,0].get_legend_handles_labels(),loc='upper center',ncol=2,frameon=False,bbox_to_anchor=(.5,1.1)); fig.tight_layout(); save(fig,'computing_time')
    return out

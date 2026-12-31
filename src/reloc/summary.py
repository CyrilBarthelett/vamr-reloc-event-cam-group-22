"""Put the results of all experiments into one table and a set of figures. Needs no GPU.

FUNCTIONS
  collect     reads every experiments/E*/results/<scene>/runs_full.csv and loads the runs
              (load_run checks that they are complete and unchanged)
  table       one row per run: recall, median errors and computing time
  scene_table   one row per scene: motion, light and quality of the map
  fast_turns  queries localized in slow and in very fast turns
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
from .failures import by_token,upstream

THRESHOLDS=((.10,3.),(.25,5.),(.50,10.))
NAMES=[f'{100*t:.0f} cm / {a:.0f}°' for t,a in THRESHOLDS]
FILTER=' + filter'      # added to the names of the E08 runs: WP3 without its uncertain matches
# Methods shown in the line plots: color and line style. WP3-A has one color, with and without the filter.
METHODS={'WP1':('#257de0','-'),'WP2':('#f47230','-'),'WP3-A':('#00b894',(0,(3,1.5))),'WP3-A'+FILTER:('#00b894','-')}
# E08 chose its limit on these scenes. The other scenes are the fair test of the filter.
TUNED=('00_peanuts_dark','01_peanuts_light','08_peanuts_running')
SHADES=('#0d3f7a','#257de0','#93bff0')                        # strict to loose threshold
SWEEPS={'E02':('WP2: events per window','events (thousands)',1e-3),'E03':('WP2: window length','ms',1),'E07':('WP2: warm-up windows','windows',1),
        'E04':('WP3: window length','ms',1),'E05':('WP3: events per window','events (thousands)',1e-3),'E06':('WP3: window position','',None)}
# Limits of the bins of the robustness plot, chosen by hand.
BINS={'speed_m_s':('Camera speed (m/s)',(0,.5,1,1.5,9)),'turning_deg_s':('Turning speed (°/s)',(0,25,50,100,999)),
      'nearest_map_cm':('Distance to nearest map image (cm)',(0,5,10,20,999)),'nearest_map_deg':('Angle to nearest map image (°)',(0,5,10,20,180)),'brightness':('Mean image brightness (0-255)',(0,30,50,70,255))}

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

def with_filter(t):
    """Rows of E01, each WP3 variant followed by the same variant of E08.
    Where E01 has no WP3-10ms, the same run is variant 10 of E04."""
    a=t[t.experiment=='E01']; e=t[(t.experiment=='E04')&(t.variant=='10')&t.scene.isin(a.scene)&~t.scene.isin(a[a.variant=='WP3-10ms'].scene)]; a=pd.concat([a,e.assign(variant='WP3-10ms')]); b=t[t.experiment=='E08']; b=b.assign(variant=b.variant+FILTER); order=[v+f for v in ('WP1','WP2','WP3-A','WP3-B','WP3-C','WP3-10ms') for f in ('',FILTER)]
    d=pd.concat([a,b[b.scene.isin(a.scene)]]); return d.assign(k=d.variant.map({v:i for i,v in enumerate(order)})).sort_values(['scene','k'],kind='stable').drop(columns='k')

def role(scene): return 'filter limit chosen here' if scene in TUNED else 'not used to choose the limit'

def filter_effect(items):
    """One row per scene and WP3 variant: how many queries (25 cm / 5 deg) the filter fixes and breaks."""
    runs={(s,v):r['data'].set_index('query_name') for e,s,v,r in items if e=='E01'}
    for e,s,v,r in items:
        if e=='E04' and v=='10': runs.setdefault((s,'WP3-10ms'),r['data'].set_index('query_name'))
    rows=[]
    for e,s,v,r in items:
        if e!='E08' or (s,v) not in runs: continue
        a=runs[s,v]; b=r['data'].set_index('query_name')
        if set(a.index)!=set(b.index): raise ValueError(f'E01 and E08 use different queries: {s} {v}')
        a=passed(a,*THRESHOLDS[1]); b=passed(b,*THRESHOLDS[1]).reindex(a.index)
        rows.append(dict(scene=s,limit_chosen_here=s in TUNED,variant=v,queries=len(a),without_filter=int(a.sum()),with_filter=int(b.sum()),fixed=int((b&~a).sum()),broken=int((a&~b).sum())))
    return pd.DataFrame(rows)

def conditions(root,scene):
    """Table of scripts/analyze_failures.py, or None if it was not made yet."""
    f=Path(root)/'experiments/E01_baseline_generalization/results'/scene/'failures/conditions.csv'
    return pd.read_csv(f).set_index('query_name') if f.is_file() else None

def scene_table(root,items):
    """One row per scene. Speed, turning and brightness are measured at the queries."""
    rows=[]
    for e,s,v,r in items:
        if (e,v)!=('E01','WP1'): continue
        c=conditions(root,s)
        if c is None: continue
        split,smap=upstream(root,r['path']); disk=by_token(Path(root)/'artifacts'/s/'disk_map',json.loads((smap/'manifest.json').read_text())['identity']['dependencies']['disk_map'])
        t=pd.read_csv(split/'frames.csv').t_frame_s; align=json.loads((disk/'alignment.json').read_text()); m=json.loads((smap/'map_summary.json').read_text())
        rows.append(dict(scene=s,duration_s=round(t.iloc[-1]-t.iloc[0],1),queries=len(c),brightness=round(c.brightness.median(),1),speed_median_m_s=round(c.speed_m_s.median(),2),speed_max_m_s=round(c.speed_m_s.max(),2),
            turning_median_deg_s=round(c.turning_deg_s.median(),1),turning_max_deg_s=round(c.turning_deg_s.max(),1),map_images_selected=align['n_map_selected'],map_images_registered=align['n_map_registered'],map_points=m['n_points'],
            reprojection_error_px=round(m['mean_point_error_px'],2),map_error_median_cm=round(100*align['ate_m']['median'],1),map_error_max_cm=round(100*align['ate_m']['max'],1)))
    return pd.DataFrame(rows)

def fast_turns(root,items,limit=200.):
    """Queries within 25 cm / 5 deg over all scenes, up to and above a turning speed (deg/s).
    Only variants that ran on every scene of E01."""
    speed={s:c.turning_deg_s for s in {s for e,s,_,_ in items if e=='E01'} if (c:=conditions(root,s)) is not None}; parts={}
    for e,s,v,r in items:
        if s in speed and e in ('E01','E08','E09','E10'):
            d=r['data'].set_index('query_name'); parts.setdefault((e,v),{})[s]=pd.DataFrame(dict(ok=passed(d,*THRESHOLDS[1]),fast=speed[s].reindex(d.index)>limit))
    rows=[]
    for (e,v),p in parts.items():
        if set(p)!=set(speed): continue
        d=pd.concat(p.values()); a,b=d[~d.fast],d[d.fast]; rows.append(dict(experiment=e,variant=v,queries=len(d),localized=int(d.ok.sum()),queries_slow=len(a),localized_slow=int(a.ok.sum()),queries_fast=len(b),localized_fast=int(b.ok.sum())))
    return pd.DataFrame(rows)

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
    effect=filter_effect(items); effect.to_csv(out/'filter_effect.csv',index=False)
    scene_table(root,items).to_csv(out/'scenes.csv',index=False); fast_turns(root,items).to_csv(out/'fast_turns.csv',index=False)
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.color':'#e4e4e0','grid.linewidth':.6,'axes.axisbelow':True})
    def save(fig,name):
        for ext in ('png','pdf'): fig.savefig(out/f'{name}.{ext}',bbox_inches='tight',dpi=170)
        plt.close(fig)
    base=with_filter(t); scenes=list(base.scene.unique()); runs={(s,v+(FILTER if e=='E08' else '')):r for e,s,v,r in items if e in ('E01','E08')}
    # 1. All methods on all scenes.
    fig,axs=plt.subplots(1,len(scenes),figsize=(3.6*len(scenes),4.2),sharex=True,squeeze=False)
    for ax,s in zip(axs[0],scenes):
        g=base[base.scene==s]; y=np.arange(len(g))[::-1]
        for n,c,m,shift in zip(NAMES,SHADES,'os^',(.22,0,-.22)): ax.scatter(g['recall '+n],y+shift,color=c,marker=m,s=42,edgecolor='white',lw=.8,label='within '+n,zorder=3)
        ax.set_yticks(y,g.variant); ax.set_xlim(20,103); ax.set_xlabel('Localized queries (%)'); ax.set_title(f'{s} ({g.queries.iloc[0]} queries)\n{role(s)}',loc='left',fontsize=9)
        for a,b in zip(y,g[NAMES[1]]): ax.text(1.02,a,str(b),transform=ax.get_yaxis_transform(),va='center',fontsize=8)
    fig.legend(*axs[0,0].get_legend_handles_labels(),loc='upper center',ncol=3,frameon=False,bbox_to_anchor=(.5,1.06)); fig.tight_layout()
    fig.text(.5,-.01,'Numbers on the right: queries within 25 cm / 5°',ha='center',va='top',fontsize=8); save(fig,'recall_by_scene')
    # 2. Error curves.
    fig,axs=plt.subplots(2,len(scenes),figsize=(3.3*len(scenes),5),sharey=True,squeeze=False)
    for j,s in enumerate(scenes):
        for v,(c,ls) in METHODS.items():
            if (s,v) not in runs: continue
            d=runs[s,v]['data']; ok=d.success.astype(bool)
            for ax,x in ((axs[0,j],100*d.err_t_m[ok]),(axs[1,j],d.err_r_deg_corr[ok])): ax.step(np.sort(x),100*np.arange(1,len(x)+1)/len(d),where='post',color=c,ls=ls,lw=2,label=v)
        axs[0,j].set(xscale='log',xlabel='Position error (cm)',xlim=(.3,300)); axs[1,j].set(xscale='log',xlabel='Rotation error (°)',xlim=(.1,180)); axs[0,j].set_title(s,loc='left',fontsize=9)
    for ax in axs[:,0]: ax.set_ylabel('Queries below error (%)')
    fig.legend(*axs[0,0].get_legend_handles_labels(),loc='upper center',ncol=4,frameon=False,bbox_to_anchor=(.5,1.04)); fig.tight_layout(); save(fig,'error_curves')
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
            if (s,v) not in runs: continue
            d=runs[s,v]['data'].set_index('query_name')
            if set(d.index)!=set(c.index): raise ValueError(f'Conditions and results have different queries: {s} {v}')
            parts.append(c[list(BINS)].assign(scene=s,method=v,ok=passed(d,*THRESHOLDS[1]).reindex(c.index)))
    if parts:
        d=pd.concat(parts); rows=[]; fig,axs=plt.subplots(1,len(BINS),figsize=(3.1*len(BINS),3.6),sharey=True)
        for ax,(k,(label,edges)) in zip(axs,BINS.items()):
            names=[f'{a:g}–{b:g}' if i<len(edges)-2 else f'over {a:g}' for i,(a,b) in enumerate(zip(edges,edges[1:]))]
            g=d.assign(bin=pd.cut(d[k],edges,labels=names,include_lowest=True)).groupby(['method','bin'],observed=False).ok.agg(['mean','size']).reset_index()
            for v,(c,ls) in METHODS.items():
                h=g[g.method==v]
                if h.empty: continue
                ax.plot(range(len(names)),100*h['mean'].astype(float),color=c,ls=ls,marker='o',ms=6,lw=2,label=v)
            g['localized']=(g['mean']*g['size']).fillna(0).round().astype(int); count={v:h.localized.tolist() for v,h in g.groupby('method')}; n=g[g.method=='WP1']['size'].tolist()
            ticks=[f'{a}\n{b} queries' for a,b in zip(names,n)]
            if 'WP3-A'+FILTER in count: ticks=[f'{a}\n{b}→{c}' for a,b,c in zip(ticks,count['WP3-A'],count['WP3-A'+FILTER])]
            ax.set_xticks(range(len(names)),ticks,fontsize=7.5); ax.set_xlabel(label); ax.set_ylim(0,103); rows.append(g.assign(condition=k))
        axs[0].set_ylabel('Within 25 cm / 5° (%)'); fig.legend(*axs[0].get_legend_handles_labels(),loc='upper center',ncol=4,frameon=False,bbox_to_anchor=(.5,1.08)); fig.tight_layout()
        fig.text(.5,-.01,'Last line under each group: localized queries of WP3-A without → with the filter. Same queries and groups for all methods. All scenes together; the filter limit was chosen on the peanuts scenes.',ha='center',va='top',fontsize=8); save(fig,'robustness')
        r=pd.concat(rows).rename(columns={'mean':'share_localized','size':'queries'}); r[['condition','bin','method','queries','localized','share_localized']].to_csv(out/'robustness.csv',index=False)
    # 5. The filter alone: scenes used to choose its limit against scenes that were not.
    if len(effect):
        fig,axs=plt.subplots(1,2,figsize=(9,3),sharey=True)
        for ax,(tuned,title) in zip(axs,((True,'Peanuts scenes: limit chosen here'),(False,'Rocket scenes: not used to choose the limit'))):
            g=effect[effect.limit_chosen_here==tuned].groupby('variant')[['queries','without_filter','with_filter','fixed','broken']].sum().reindex(['WP3-A','WP3-B','WP3-C','WP3-10ms']).dropna().astype(int)
            for y,(v,r) in enumerate(g.iterrows()):
                a,b=100*r.without_filter/r.queries,100*r.with_filter/r.queries; ax.plot([a,b],[y,y],color='#00b894',lw=2,zorder=2)
                ax.scatter([a],[y],s=48,facecolor='white',edgecolor='#00b894',lw=1.8,zorder=3,label='without filter' if not y else None); ax.scatter([b],[y],s=48,color='#00b894',zorder=3,label='with filter' if not y else None)
                ax.text(1.02,y,f'{r.without_filter}→{r.with_filter} of {r.queries}  (+{r.fixed} −{r.broken})',transform=ax.get_yaxis_transform(),va='center',fontsize=8)
            ax.set_yticks(range(len(g)),g.index); ax.set_ylim(3.5,-.5); ax.set_xlim(60,101); ax.set_xlabel('Within 25 cm / 5° (%)'); ax.set_title(title,loc='left',fontsize=9)
        fig.legend(*axs[0].get_legend_handles_labels(),loc='upper center',ncol=2,frameon=False,bbox_to_anchor=(.5,1.09)); fig.tight_layout(); save(fig,'filter_effect')
    # 6. Computing time.
    fig,axs=plt.subplots(1,len(scenes),figsize=(3.6*len(scenes),3.6),squeeze=False)
    for ax,s in zip(axs[0],scenes):
        g=base[base.scene==s]; y=np.arange(len(g))[::-1]; e=g.reconstruction_s.fillna(0)
        ax.barh(y,g.localization_s,height=.6,color='#257de0',label='matching and pose'); ax.barh(y,e,left=g.localization_s,height=.6,color='#f47230',label='E2VID reconstruction')
        for a,b in zip(y,g.localization_s+e): ax.text(b,a,f' {b:.1f}',va='center',fontsize=8)
        ax.set_yticks(y,g.variant); ax.grid(axis='y',visible=False); ax.margins(x=.15); ax.set_xlabel('Median time per query (s)'); ax.set_title(s,loc='left',fontsize=9)
    fig.legend(*axs[0,0].get_legend_handles_labels(),loc='upper center',ncol=2,frameon=False,bbox_to_anchor=(.5,1.07)); fig.tight_layout(); save(fig,'computing_time')
    return out

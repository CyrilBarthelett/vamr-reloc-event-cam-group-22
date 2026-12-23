"""Load finished localization runs and compare them. Needs no GPU.

FUNCTIONS
  load_run        loads one run and checks that it is complete, unchanged and used all
                  queries. Tests with a few queries are refused.
  conditions      the scene, map, queries and settings a run was made with
  compatibility   checks whether runs may be compared:
                    strict       everything except the method must be the same
                    robustness   other differences are allowed on purpose (WP4)
  metrics         recall and median errors of every run, with raw and corrected rotation
  paired          compares two runs query by query: how many queries only the second run
                  solves ("gains"), only the first solves ("losses"), and the typical
                  difference in error

READING THE NUMBERS
Recall counts all queries. Median errors only count queries with a pose, so a method that
fails often can still have a small median. Always look at both.

analysis_stage.py uses these functions to make the final tables and figures.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .artifacts import digest
from .config import inside, sha256_file

STAGES=('frames_sp','e2vid_sp','einexus')
REQUIRED=('results.csv','query_diagnostics.csv','run_config.json','reference_diagnostics.csv','summary_raw.csv','summary_corrected.csv','resolved_config.json')

def load_run(path, *, exported=False):
    """Exported mode is ONLY for offline CSV snapshots; missing correspondence files are not verified."""
    path=Path(path); m=json.loads((path/'manifest.json').read_text()); s=m['identity']; r=json.loads((path/'run_config.json').read_text())
    if m['status']!='complete' or s['stage'] not in STAGES or r['status']!='complete' or not r['full'] or not s['inputs']['full'] or r['identity']!=s or path.name!=digest(s): raise ValueError('Not a completed full localization artifact')
    if not set(REQUIRED)<=set(m['outputs']): raise ValueError('Missing output inventory')
    for name,h in m['outputs'].items():
        f=inside(path,name)
        if exported and name.startswith('corr/') and not f.exists(): continue
        if not f.is_file() or sha256_file(f)!=h: raise ValueError(f'Invalid output: {f}')
    d=pd.read_csv(path/'results.csv'); q=pd.read_csv(path/'query_diagnostics.csv')
    if d.query_name.duplicated().any() or q.query_name.duplicated().any() or set(d.query_name)!=set(s['inputs']['selected_queries']) or set(q.query_name)!=set(d.query_name): raise ValueError('Query inventory mismatch')
    if not d.success.isin([True,False]).all(): raise ValueError('Invalid success flag')
    if not np.isfinite(d.t_ref_s).all(): raise ValueError('Invalid timestamps')
    for col in ['err_t_m','err_r_deg','err_r_deg_corr']:
        if not np.isfinite(d.loc[d.success,col]).all() or (d.loc[d.success,col]<0).any(): raise ValueError('Invalid successful pose errors')
    return dict(path=path,spec=s,config=r,data=d,diag=q,token=digest(m),exported=exported)

def conditions(run):
    s=run['spec']; return dict(scene=s['scene'],calibration=s['calibration_sha256'],queries=s['inputs']['queries'],map=s['dependencies']['superpoint_map'],split=s['dependencies']['split'],rotation=s['inputs']['rotation_correction'],thresholds=s['parameters']['evaluation']['recall_thresholds'])

def compatibility(runs,mode):
    # Strict mode controls scene, queries, map and evaluation. Robustness mode permits intentional changes;
    # paired analyses still require same scene/calibration and matching query names/timestamps.
    if mode not in ('strict','robustness') or not runs: raise ValueError('Invalid comparison')
    c={k:conditions(v) for k,v in runs.items()}; first=next(iter(c.values()))
    if mode=='strict' and any(v!=first for v in c.values()): raise ValueError('Strict comparison conditions differ')
    if mode=='strict':
        base=next(iter(runs.values()))['data'].set_index('query_name').t_ref_s.sort_index()
        for r in runs.values():
            t=r['data'].set_index('query_name').t_ref_s.sort_index()
            if not base.index.equals(t.index) or not np.allclose(base,t,atol=2e-6,rtol=0): raise ValueError('Strict query timestamps differ')
    return pd.DataFrame(c).T

def metrics(runs):
    rows=[]
    for label,r in runs.items():
        d=r['data']; ok=d.success.astype(bool)
        for kind,col in [('raw','err_r_deg'),('corrected','err_r_deg_corr')]:
            for t,a in conditions(r)['thresholds']:
                passed=ok & (d.err_t_m<=t)&(d[col]<=a)
                rows.append(dict(experiment=label,rotation=kind,threshold_m=t,threshold_deg=a,n=len(d),poses=int(ok.sum()),median_position_m=d.loc[ok,'err_t_m'].median(),median_rotation_deg=d.loc[ok,col].median(),passed=int(passed.sum()),recall=passed.mean()))
    return pd.DataFrame(rows)

def paired(runs):
    import itertools
    rows=[]
    for (a,x),(b,y) in itertools.combinations(runs.items(),2):
        cx,cy=conditions(x),conditions(y)
        if any(cx[k]!=cy[k] for k in ('scene','calibration','thresholds')): continue
        d=x['data'].merge(y['data'],on='query_name',suffixes=('_a','_b')); d=d[np.isclose(d.t_ref_s_a,d.t_ref_s_b,atol=2e-6,rtol=0)]
        t,r=cx['thresholds'][0]; pa=d.success_a & (d.err_t_m_a<=t)&(d.err_r_deg_corr_a<=r); pb=d.success_b & (d.err_t_m_b<=t)&(d.err_r_deg_corr_b<=r)
        both=d.success_a & d.success_b
        rows.append(dict(a=a,b=b,shared=len(d),both_poses=int(both.sum()),gains=int((~pa&pb).sum()),losses=int((pa&~pb).sum()),median_delta_m=(d.loc[both,'err_t_m_b']-d.loc[both,'err_t_m_a']).median(),median_delta_deg=(d.loc[both,'err_r_deg_corr_b']-d.loc[both,'err_r_deg_corr_a']).median()))
    return pd.DataFrame(rows)

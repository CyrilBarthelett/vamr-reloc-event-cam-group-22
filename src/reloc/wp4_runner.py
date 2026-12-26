"""Run the variants of an experiment one after the other.

FUNCTIONS
  plan      lists the variants of an experiment. Nothing is computed.
  execute   for every variant: checks the maps, reconstructs images with E2VID if the
            variant uses WP2, then localizes the queries
  choose_smoke_queries   picks up to 5 queries, spread over the recording, for a quick test

IMPORTANT OPTIONS OF execute
  dry_run         True by default: only returns the plan
  run_smoke       run at most 5 queries, spread over the recording
  run_full        run all queries
  max_new_runs    maximum number of variants to run. Reused results count too.
  stop_on_error   True: stop at the first error. False: note it and go on.
  smoke_ids       choose the test queries yourself

`paths` gives the split, DISK map and SuperPoint map of every scene. They must exist
already: this file never builds a map, because that takes long and all variants must use
the same one. Even a small test of a WP2 variant reconstructs the images of all queries.

The files in experiments/ use this through experiment_cli.py.
"""
from pathlib import Path
from .wp4_config import expand,materialize

def plan(root,preset,scenes=None,map_step=None):
    return [dict(label=label,experiment=e,mode=e['localization']['query_mode'],window=e['einexus']['windows'][e['einexus']['window']] if e['localization']['query_mode']=='events' else e['e2vid'] if e['localization']['query_mode']=='e2vid' else None) for label,e in expand(root,preset,scenes,map_step)]

def choose_smoke_queries(split_folder):
    """Return the frame numbers of up to 5 queries, spread over the recording."""
    import numpy as np
    import pandas as pd
    # The first line of queries.csv is a comment with metadata.
    queries = pd.read_csv(Path(split_folder) / 'queries.csv', comment='#')
    if 'frame_id' not in queries.columns:
        raise ValueError('Missing frame_id column in queries.csv')
    if queries.empty:
        raise ValueError('The shared query set is empty')
    positions = np.unique(np.linspace(0, len(queries) - 1, min(5, len(queries)), dtype=int))
    return queries.iloc[positions]['frame_id'].astype(int).tolist()

def execute(root,rows,paths,*,dry_run=True,run_smoke=False,run_full=False,max_new_runs=1,stop_on_error=True,smoke_ids=None):
    """Budget is a conservative cap on attempted configurations, including cache hits.
    E2VID smoke runs still require a full reconstruction artifact. Stages verify reuse
    against actual runtime and inputs; dry run never initializes models or writes files.
    """
    if dry_run: return rows
    if not (run_smoke or run_full): raise ValueError('Enable smoke or full execution')
    if type(max_new_runs) is not int or max_new_runs<1: raise ValueError('Positive run limit required')
    from .mapping import read_split
    from .localization_stage import upstream,run_localization
    from .e2vid_stage import reconstruct_e2vid,validate_settings
    output=[]
    for row in rows[:max_new_runs]:
        try:
            cfg=materialize(root,row['experiment']); mode=row['mode']; p=paths[cfg['scene']['scene']]
            split,disk,sp=(Path(p[k]) for k in ('split','disk_map','superpoint_map'))
            read_split(cfg,split); upstream(cfg,split,sp,disk,None,'frames')
            e2=None
            if mode=='e2vid':
                # E2VID and EI-Nexus both have a package called "utils", and Python cannot load
                # both in one process. E2VID therefore runs in a process of its own.
                import subprocess, sys
                from .wp4_config import digest
                validate_settings(cfg)
                script=Path(root)/'scripts/reconstruct_e2vid.py'
                subprocess.run([sys.executable,str(script),str(split),'--experiment','wp4_'+digest(row['experiment'])],check=True)
                e2=reconstruct_e2vid(cfg,split)  # finds the saved result, loads no network
            args=(cfg,split,sp,disk,e2); result={'label':row['label']}
            if run_smoke:
                ids = smoke_ids
                if ids is None: ids = choose_smoke_queries(split)
                result['smoke']=str(run_localization(*args,mode=mode,smoke_ids=ids))
            if run_full: result['full']=str(run_localization(*args,mode=mode))
            output.append(result)
        except Exception as exc:
            output.append({'label':row['label'],'error':str(exc)})
            if stop_on_error: raise
    return output

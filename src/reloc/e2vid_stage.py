"""Pipeline step 4 (WP2 only): turn the events of every query into an image.

WHAT IT DOES
`reconstruct_e2vid(cfg, split_path)` goes through all queries. For each one it selects the
events, runs the E2VID network and saves the image. The window selection and the network
call are in e2vid.py; this file checks the inputs and stores the output.
With e2vid.model event_picture (E10), event_picture.py makes the image without a network.

INPUT   the split artifact, events.h5 and the E2VID weights; uses the GPU; needs no map
OUTPUT  artifacts/<scene>/e2vid/<fingerprint>/
  images/                       one image per query, still with lens distortion
  reconstruction_manifest.csv   per query: status, number of events, window times, warm-up
                                windows really used, computing time
  config.json                   settings and library versions

STATUS OF A QUERY
  ok                     image created
  ok_low_events          image created, but from few events; it may be poor
  skipped_few_events     too few events, no image
  skipped_out_of_range   the window leaves the recording, no image
Queries without an image count as not localized.

SETTINGS  section e2vid of the experiment file. `validate_settings` refuses windows above the
values in its "limits" section. The settings are tested in E02, E03 and E07.
RUN IT WITH  scripts/reconstruct_e2vid.py
"""
import json, platform, subprocess, time
from pathlib import Path
import numpy as np
import pandas as pd
from .config import sha256_file, inside
from .artifacts import ArtifactStore, identity
from .mapping import read_split
from .dependencies import git_revision
from .data import load_scene
from .e2vid import plan_windows, read_arrays, Runner
from .event_picture import EventPicture
from .sp_stage import checkpoint

REQUIRED=['config.json','reconstruction_manifest.csv']
PICTURE='event_picture'    # value of e2vid.model in E10: a plain picture instead of the network

def prepare_repo(cfg):
    commit=cfg['project']['software']['e2vid_commit']
    if len(commit)!=40 or any(c not in '0123456789abcdef' for c in commit): raise ValueError('Pinned E2VID commit required')
    repo=Path(cfg['paths']['external_root'])/('rpg_e2vid-'+commit); repo.parent.mkdir(parents=True,exist_ok=True)
    if not repo.exists():
        subprocess.run(['git','clone','--no-checkout','https://github.com/uzh-rpg/rpg_e2vid.git',str(repo)],check=True)
        subprocess.run(['git','-C',str(repo),'checkout','--detach',commit],check=True)
        subprocess.run(['git','-C',str(repo),'submodule','update','--init','--recursive'],check=True)
    if git_revision(repo)[0]!=commit: raise ValueError('Wrong E2VID revision')
    return repo

def validate_settings(cfg):
    s=cfg['experiment']['e2vid']; ec=cfg['scene']['events']; cal=json.loads(Path(cfg['paths']['calibration']).read_text())['cameras']['event']
    if s['model'] not in ('E2VID_lightweight',PICTURE) or s['event_time_unit']!=ec['time_unit'] or s['event_time_offset_s']!=ec['time_offset_s'] or s['sensor']!=[cal['width'],cal['height']]: raise ValueError('E2VID settings disagree with scene/model')
    if s['window_mode']=='count' and type(s['n_events']) is not int: raise ValueError('Integer event count required')
    if s['warmup_windows']>cfg['experiment']['limits']['warmup_windows_max'] or (s['window_mode']=='count' and s['n_events']>cfg['experiment']['limits']['n_events_max']) or (s['window_mode']=='time' and s['t_ms']>cfg['experiment']['limits']['window_ms_max']): raise ValueError('Window exceeds configured split limits')
    if s['model']==PICTURE and s['warmup_windows']: raise ValueError('The event picture has no memory: set warmup_windows to 0')
    return s

def reconstruct_e2vid(cfg,split_path):
    import torch, cv2
    s=validate_settings(cfg); w,h=s['sensor']; _,token=read_split(cfg,split_path); split=Path(split_path)
    event_hash=sha256_file(cfg['paths']['files']['events'])
    if event_hash!=json.loads((split/'manifest.json').read_text())['identity']['inputs']['events']: raise ValueError('Event file changed; prepare scene again')
    weights=checkpoint(cfg,'e2vid'); repo=prepare_repo(cfg); device=cfg['project']['device']
    runtime=dict(python=platform.python_version(),torch=str(torch.__version__),numpy=np.__version__,opencv=cv2.__version__,device=device,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,repo=git_revision(repo))
    impl={n:sha256_file(Path(__file__).with_name(n)) for n in ('e2vid.py','e2vid_stage.py','event_picture.py','data.py','dependencies.py')}
    spec=identity(cfg,'e2vid',inputs={'events':event_hash,'checkpoint':sha256_file(weights)},implementation=impl,runtime=runtime,dependencies={'split':token}); store=ArtifactStore(cfg['paths']['artifact_root'])
    if cfg['project']['reuse'] and store.verify(spec,REQUIRED): print('Reusing verified E2VID reconstruction'); return store.path(spec)
    queries=pd.read_csv(split/'queries.csv',comment='#',dtype={'frame_id':str}); tmp=store.begin(spec); (tmp/'images').mkdir(); scene=load_scene(cfg); rows=[]; required=REQUIRED.copy()
    try:
        runner=EventPicture(w,h) if s['model']==PICTURE else Runner(repo,weights,device,s,w,h)
        from tqdm.auto import tqdm
        for q in tqdm(list(queries.itertuples(index=False)),desc='E2VID'):
            start=time.perf_counter(); t=float(q.t_ref_s)+s['t_offset_s']; plan=plan_windows(scene.events,t,s)
            row=dict(query_name=q.name,frame_id=q.frame_id,t_frame_s=q.t_frame_s,t_ref_s=t,status=plan['status'],window_mode=s['window_mode'],t_ref_mode=s['t_ref_mode'],warmup_requested=s['warmup_windows'],warmup_used=plan['warmup_used'],png=None,note=None)
            if plan['status']=='ok':
                a,b=plan['windows'][-1]; n=b-a; ev=scene.events; ta,tb=(ev.t[a].item(),ev.t[b-1].item()) if n else (None,None)
                row.update(n_events_target=n,win_start_s=float(ev.raw_to_s(ta)) if n else None,win_end_s=float(ev.raw_to_s(tb)) if n else None,duration_ms=round((tb-ta)/ev.scale*1000,3) if n else 0,events_per_pixel=round(n/(w*h),4))
                row['status']='skipped_few_events' if n<s['min_events_to_reconstruct'] else ('ok_low_events' if n/(w*h)<s['low_events_per_pixel'] else 'ok')
                if row['status'].startswith('ok'):
                    arrays,dropped=read_arrays(ev,plan,w,h); row.update(n_events_fed_total=sum(map(len,arrays)),n_dropped_out_of_bounds=dropped,warmup_used=sum(len(a)>0 for a in arrays[:-1]))
                    img=runner.reconstruct(arrays); rel='images/'+Path(q.name).stem+'.png'
                    if not cv2.imwrite(str(inside(tmp,rel)),img): raise IOError(rel)
                    row['png']=rel; required.append(rel)
            row['seconds_elapsed']=round(time.perf_counter()-start,2); rows.append(row)
        pd.DataFrame(rows).to_csv(tmp/'reconstruction_manifest.csv',index=False)
        (tmp/'config.json').write_text(json.dumps(dict(settings=s,runtime=runtime,n_queries=len(rows),image_coordinates='distorted'),indent=2))
        return store.complete(spec,tmp,required,resolved_config=cfg)
    finally: scene.events.close()

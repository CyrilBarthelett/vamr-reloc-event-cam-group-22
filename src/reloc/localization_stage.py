"""Pipeline step 5: estimate the camera pose of every query.

WHAT IT DOES
`run_localization(...)` runs one method for all queries, or only for some (smoke_ids):
  mode "frames"   WP1  ordinary image
  mode "e2vid"    WP2  image reconstructed from events
  mode "events"   WP3  events directly; `window` selects window A, B or C
For every query it
  1. loads the image or events and removes the lens distortion;
  2. extracts features and matches them with all map images;
  3. computes the pose from the matched 3D points (superpoint_localize.py);
  4. compares the pose with the ground truth (evaluate.py).
All methods share the map, the queries and the pose calculation. The features and the
matching network differ: LightGlue for WP1 and WP2, EI-Nexus for WP3.

INPUT   split, DISK map and SuperPoint map artifacts, for WP2 also the E2VID artifact.
        `upstream` checks that they belong together. Uses the GPU.
OUTPUT  artifacts/<scene>/<frames_sp, e2vid_sp or einexus>/<fingerprint>/
        Tests with a few queries go to smoke_artifacts/ and never mix with full results.
  results.csv                 pose, errors and status of every query
  query_diagnostics.csv       number of features and matches, computing time
  reference_diagnostics.csv   matches with every single map image
  summary_raw.csv, summary_corrected.csv   recall and median errors, without and with the
                              rotation correction
  corr/                       matched points of every query, for figures

Failed queries stay in results.csv and count as misses. The ground truth is only used to
measure errors and never to compute a pose.
RUN IT WITH  scripts/run_localization.py
"""
import json, time, platform, sys, shutil, copy
from pathlib import Path
import numpy as np
import pandas as pd
from .config import sha256_file, inside
from .artifacts import ArtifactStore, identity
from .mapping import read_split, REQUIRED as DISK_REQUIRED
from .sp_stage import checkpoint, prepare_repo, REQUIRED as SP_REQUIRED
from .e2vid_stage import REQUIRED as E2_REQUIRED
from .dependencies import git_revision, verify_import
from .data import load_scene
from .events import WindowSpec, window_indices, read_window
from . import evaluate, einexus, superpoint_map as sp, superpoint_localize as sl

REQUIRED=['results.csv','query_diagnostics.csv','reference_diagnostics.csv','summary_raw.csv','summary_corrected.csv','run_config.json']

def verified(cfg,path,stage,required):
    path=Path(path).resolve(); store=ArtifactStore(cfg['paths']['artifact_root']); spec=json.loads((path/'manifest.json').read_text())['identity']
    if spec['stage']!=stage or spec['scene']!=cfg['scene']['scene'] or spec['calibration_sha256']!=cfg['calibration_sha256'] or store.path(spec)!=path: raise ValueError('Incompatible '+stage)
    token=store.verify(spec,required)
    if not token: raise ValueError('Invalid '+stage)
    return spec,token

def upstream(cfg,split_path,map_path,disk_path,e2vid_path,mode):
    _,st=read_split(cfg,split_path)
    ds,dt=verified(cfg,disk_path,'disk_map',DISK_REQUIRED)
    ms,mt=verified(cfg,map_path,'superpoint_map',SP_REQUIRED)
    if ds['dependencies']['split']!=st or ms['dependencies']['disk_map']!=dt: raise ValueError('Map/split dependency mismatch')
    if ds['parameters']!=cfg['experiment']['disk_mapping']: raise ValueError('DISK settings mismatch')
    expected=identity(cfg,'superpoint_map',inputs=ms['inputs'],implementation=ms['implementation'],runtime=ms['runtime'],dependencies={'disk_map':dt})
    if expected!=ms: raise ValueError('SuperPoint settings mismatch')
    deps={'split':st,'superpoint_map':mt}
    if mode=='e2vid':
        es,et=verified(cfg,e2vid_path,'e2vid',E2_REQUIRED)
        expected=identity(cfg,'e2vid',inputs=es['inputs'],implementation=es['implementation'],runtime=es['runtime'],dependencies={'split':st})
        if expected!=es: raise ValueError('E2VID settings or split mismatch')
        deps['e2vid']=et
    return deps,ms

def run_localization(cfg,split_path,map_path,disk_path,e2vid_path=None,*,mode=None,window=None,smoke_ids=None):
    import torch, cv2, pycolmap
    from tqdm.auto import tqdm
    cfg=copy.deepcopy(cfg); loc=cfg['experiment']['localization']; QUERY_MODE=mode or loc['query_mode']; EVENT_WINDOW=window or cfg['experiment']['einexus']['window']; loc['query_mode']=QUERY_MODE; cfg['experiment']['einexus']['window']=EVENT_WINDOW
    if QUERY_MODE not in ('frames','e2vid','events'): raise ValueError('Unsupported modality')
    if loc['reference_matching']!='exhaustive' or loc['refine_focal_length'] or loc['refine_extra_params'] or loc['min_inliers']!=0 or loc['event_image_orientation']!='as_is': raise ValueError('Unsupported localization settings')
    TOP_K=loc['top_k']; MIN_EVENTS=1000; role='frame' if QUERY_MODE=='frames' else 'event'; RANSAC_PX=loc['ransac_max_error_px'][role]; RANSAC_SEED=loc['seed']; SEED=loc['model_seed']; device=cfg['project']['device']
    if pycolmap.__version__!=cfg['project']['software']['pycolmap_sp']: raise ValueError('Wrong PyCOLMAP version')
    deps,ms=upstream(cfg,split_path,map_path,disk_path,e2vid_path,QUERY_MODE)
    split_path=Path(split_path); map_path=Path(map_path); E2VID_RUN=Path(e2vid_path) if e2vid_path else None
    queries=pd.read_csv(split_path/'queries.csv',comment='#',dtype={'frame_id':str}); full=smoke_ids is None
    if not full:
        ids=set(map(int,smoke_ids)); queries=queries[queries.frame_id.astype(int).isin(ids)]
        if len(queries)!=len(ids) or not ids: raise ValueError('Missing smoke query')
    inputs={'queries':sha256_file(split_path/'queries.csv'),'selected_queries':queries.name.tolist(),'full':full,'rotation_correction':sha256_file(Path(disk_path)/'rotation_correction.json')}
    if QUERY_MODE=='frames': inputs['images']={n:sha256_file(inside(Path(cfg['paths']['files']['images_dir']),n)) for n in queries.name}
    if QUERY_MODE=='events':
        inputs['events']=sha256_file(cfg['paths']['files']['events'])
        if inputs['events']!=json.loads((split_path/'manifest.json').read_text())['identity']['inputs']['events']: raise ValueError('Event source changed')
    weights=checkpoint(cfg,'superpoint'); ckpt=checkpoint(cfg,'einexus'); inputs['checkpoints']={n:sha256_file(checkpoint(cfg,n)) for n in ('einexus','superpoint')}
    repos={n:prepare_repo(cfg,n) for n in ('einexus','lightglue')}; sys.path.insert(0,str(repos['lightglue']))
    import lightglue
    verify_import(repos['lightglue'],lightglue)
    torch.hub.set_dir(str(Path(cfg['paths']['checkpoint_root'])/'torch/hub')); target=Path(torch.hub.get_dir())/'checkpoints/superpoint_v1.pth'; target.parent.mkdir(parents=True,exist_ok=True); shutil.copyfile(weights,target)
    ns=einexus.prepare_einexus_imports(repos['einexus']); verify_import(repos['einexus'],sys.modules[ns['EIM'].__module__]); ns['setup'](SEED,True,False,8); model,info=einexus.load_model(ns,ckpt,device=device)
    if info['missing'] or info['unexpected']: raise ValueError('Checkpoint key mismatch')
    model.event_extractor.extractor.detection_top_k=TOP_K
    matcher=lightglue.LightGlue(features='superpoint').eval().to(device) if QUERY_MODE!='events' else None
    if matcher is not None:
        inputs['lightglue_weights']={p.name:sha256_file(p) for p in target.parent.glob('*superpoint*lightglue*') if p.is_file()}
        if inputs['lightglue_weights']!=ms['inputs']['lightglue_weights']: raise ValueError('LightGlue weights mismatch')
    # EI-Nexus keeps every match by default. A window may set min_confidence to drop uncertain ones.
    min_conf=cfg['experiment']['einexus']['windows'][EVENT_WINDOW].get('min_confidence',0.)
    match=(lambda a,b:sp.standard_match(matcher,a,b)) if matcher is not None else (lambda a,b:sl.drop_uncertain(*sl.event_match(model,a,b),min_conf))
    method={'frames':'frames_sp','e2vid':'e2vid_sp','events':'einexus'}[QUERY_MODE]
    runtime=dict(python=platform.python_version(),torch=str(torch.__version__),numpy=np.__version__,pycolmap=pycolmap.__version__,opencv=cv2.__version__,cuda=torch.version.cuda,device=device,gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,repos={n:git_revision(p) for n,p in repos.items()})
    impl={n:sha256_file(Path(__file__).with_name(n)) for n in ('localization_stage.py','superpoint_localize.py','superpoint_map.py','einexus.py','data.py','events.py','evaluate.py','dependencies.py')}
    spec=identity(cfg,method,inputs=inputs,implementation=impl,runtime=runtime,dependencies=deps); store=ArtifactStore(Path(cfg['paths']['artifact_root']) if full else Path(cfg['paths']['root'])/'smoke_artifacts')
    if cfg['project']['reuse'] and store.verify(spec,REQUIRED): print('Reusing verified localization'); return store.path(spec)
    scene=load_scene(cfg,with_events=QUERY_MODE=='events',check_files=False)
    try:
        check=queries.merge(scene.frames.rename(columns={'filename':'name'})[['name','t_ref_s']],on='name',suffixes=('_q','_f'),validate='one_to_one')
        if len(check)!=len(queries) or not np.allclose(check.t_ref_s_q,check.t_ref_s_f,atol=2e-6,rtol=0) or not all(scene.gt.contains(t) for t in queries.t_ref_s): raise ValueError('Query timestamps mismatch')
        rec,refs,points=sl.load_map(map_path,json.loads((map_path/'map_config.json').read_text()),scene.calib.camera('frame'))
        if set(refs)&set(pd.read_csv(split_path/'queries.csv',comment='#').name): raise ValueError('Reference/query overlap')
        R_corr=evaluate.load_rotation_correction(Path(disk_path)/'rotation_correction.json'); cam=scene.calib.camera(role); thresholds=cfg['experiment']['evaluation']['recall_thresholds']
        windows={k:WindowSpec(w['mode'],w['duration_ms'] if w['mode']=='time' else w['n_events'],w['anchor']) for k,w in cfg['experiment']['einexus']['windows'].items()}
        und=einexus.EventUndistorter(cam) if QUERY_MODE=='events' else None
        manifest=None
        if QUERY_MODE=='e2vid':
            manifest=pd.read_csv(E2VID_RUN/'reconstruction_manifest.csv').set_index('query_name',verify_integrity=True)
            allq=pd.read_csv(split_path/'queries.csv',comment='#')
            if set(manifest.index)!=set(allq.name) or not np.allclose(manifest.loc[allq.name,'t_ref_s'],allq.t_ref_s,atol=2e-6,rtol=0): raise ValueError('E2VID query mismatch')
        def prepare(q):
            meta={'representation':'frame' if role=='frame' else ('e2vid' if QUERY_MODE=='e2vid' else 'voxel16')}
            diag={}
            if QUERY_MODE=='events':
                spec=windows[EVENT_WINDOW]; w=window_indices(scene.events,float(q['t_ref_s']),spec,MIN_EVENTS)
                meta.update(window_anchor=spec.anchor,window_mode=spec.mode,window_value=spec.value,window_start_s=w.t_start_s,window_end_s=w.t_end_s,n_events=w.n_events)
                if w.status!='ok': return None,meta,diag,w.status
                ev=read_window(scene.events,w)
                # Reject invalid raw coordinates before LUT indexing, then reject invalid undistorted coordinates.
                x,y,t,p=[np.asarray(ev[k]) for k in ('x','y','t_s','p')]
                good=np.isfinite(x)&np.isfinite(y)&np.isfinite(t)&np.isfinite(p)&(x>=0)&(x<cam.width)&(y>=0)&(y<cam.height)
                x,y,t,p=x[good],y[good],t[good],p[good]; x,y=und(x,y)
                good=np.isfinite(x)&np.isfinite(y)&(x>=0)&(x<cam.width)&(y>=0)&(y<cam.height)
                x,y,t,p=x[good],y[good],t[good],p[good]
                diag.update(n_valid_events=len(t),n_removed_events=w.n_events-len(t))
                if len(t)<MIN_EVENTS or t[-1]<=t[0] or np.any(np.diff(t)<0): return None,meta,diag,'skipped_invalid_events'
                rep=ns['events_to_voxel_grid'](dict(x=x.astype(np.float32),y=y.astype(np.float32),t=t.astype(np.float64),p=p.astype(np.float32)),(16,cam.height,cam.width))
                mask=einexus.event_mask(x,y,cam.width,cam.height)
                return (rep,mask),meta,diag,'ok'
            if QUERY_MODE=='e2vid':
                r=manifest.loc[q['name']]
                if not str(r.status).startswith('ok'): return None,meta,diag,str(r.status)
                meta.update(window_anchor=r.t_ref_mode,window_mode=r.window_mode,window_value=(cfg['experiment']['e2vid']['n_events'] if r.window_mode=='count' else cfg['experiment']['e2vid']['t_ms']),warmup_k=r.warmup_requested,warmup_used=r.warmup_used,window_start_s=r.win_start_s,window_end_s=r.win_end_s,n_events=r.n_events_target)
                if not str(r.status).startswith('ok'): return None,meta,diag,str(r.status)
                path=inside(E2VID_RUN,str(r.png))
            else: path=Path(cfg['paths']['files']['images_dir'])/q['name']
            gray=cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)
            if gray is None: raise FileNotFoundError(path)
            assert gray.shape==(cam.height,cam.width)
            return einexus.undistort_gray(gray,cam),meta,diag,'ok'
        dest=store.begin(spec); (dest/'corr').mkdir(); rows=[]; diags=[]; refs_diag=[]
        def sync():
            if torch.cuda.is_available(): torch.cuda.synchronize()
        for q in tqdm(queries.to_dict('records'),desc=method):
            sync(); t0=time.perf_counter(); est=None
            prepared,meta,diag,status=prepare(q); sync(); t1=time.perf_counter(); diag['preprocessing_s']=t1-t0
            if status=='ok':
                f=sl.event_features(model,*prepared) if QUERY_MODE=='events' else sp.extract(model,prepared,TOP_K)
                sync(); diag['extraction_s']=time.perf_counter()-t1
                if len(f['scores'])==0: status='no_features'
                else:
                    est,status,d,rd,corr=sl.localize_features(f,refs,points,match,cam,RANSAC_PX,RANSAC_SEED); diag.update(d); refs_diag.extend(dict(query_name=q['name'],**r) for r in rd)
                    if loc['save_correspondences']: np.savez_compressed(dest/'corr'/(Path(q['name']).stem+'.npz'),**corr)
            elapsed=time.perf_counter()-t0; meta['run_id']=store.path(spec).name
            rows.append(evaluate.make_result_row(q,method=method,camera=role,gt=scene.gt,calib=scene.calib,est=est,status=status,meta=meta,thresholds=thresholds,runtime_s=elapsed,R_corr=R_corr)); diags.append(dict(query_name=q['name'],status=status,total_s=elapsed,**diag))
        df=evaluate.results_frame(rows,thresholds); evaluate.save_results(df,dest/'results.csv'); pd.DataFrame(diags).to_csv(dest/'query_diagnostics.csv',index=False); pd.DataFrame(refs_diag,columns=['query_name','reference','n_matches','n_2d3d']).to_csv(dest/'reference_diagnostics.csv',index=False)
        for corrected in (False,True): evaluate.summarize(df,thresholds,corrected=corrected).to_csv(dest/('summary_corrected.csv' if corrected else 'summary_raw.csv'),index=False)
        (dest/'run_config.json').write_text(json.dumps(dict(status='complete',mode=QUERY_MODE,window=EVENT_WINDOW if QUERY_MODE=='events' else None,full=full,identity=spec),indent=2)); return store.complete(spec,dest,REQUIRED,resolved_config=cfg)
    finally:
        if scene.events is not None: scene.events.close()

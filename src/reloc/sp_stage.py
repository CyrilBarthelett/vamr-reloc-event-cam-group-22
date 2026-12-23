"""Pipeline step 3: build the SuperPoint map used for localization.

WHY A SECOND MAP
All methods must be compared on the same map, and EI-Nexus (WP3) works with SuperPoint
features. So we keep the camera poses of the DISK map and compute new 3D points from
SuperPoint features.

WHAT IT DOES
`build_superpoint_map(cfg, disk_path)`:
  1. checks the DISK map, the network weights and the external code;
  2. extracts SuperPoint features from every map image;
  3. matches all pairs of map images and removes geometrically wrong matches;
  4. computes the 3D points while the camera poses stay fixed;
  5. checks the map and saves which feature belongs to which 3D point.
The calculations themselves are in superpoint_map.py.

INPUT   the DISK map artifact, the map images and the weights in checkpoints/; uses the GPU
OUTPUT  artifacts/<scene>/superpoint_map/<fingerprint>/, in particular
  sfm/                  the map (COLMAP format)
  features.h5           features of every map image
  associations.h5       3D point of every feature, or -1 if it has none
  reference_stats.csv   share of useful features per map image
  map_summary.json      size and quality of the map

ALSO USED BY OTHER STEPS
  checkpoint     returns a weights file after checking its fingerprint
  prepare_repo   downloads EI-Nexus or LightGlue in the exact version we use

RUN IT WITH  scripts/build_superpoint_map.py
"""
import json, itertools, platform, sys, subprocess, shutil, os
from pathlib import Path
import numpy as np
from .config import sha256_file, inside
from .artifacts import ArtifactStore, identity
from .mapping import REQUIRED as DISK_REQUIRED
from .dependencies import git_revision, verify_import
from . import superpoint_map as sp

REQUIRED=['features.h5','associations.h5','matches.h5','pairs.txt','reference_stats.csv','map_summary.json','map_config.json']+['sfm/'+n+'.bin' for n in ('images','cameras','points3D','rigs','frames')]
REPOS={'einexus':('EI-Nexus_official','https://github.com/ZhonghuaYi/EI-Nexus_official.git'),'lightglue':('LightGlue','https://github.com/cvg/LightGlue.git')}

def checkpoint(cfg,name):
    m=cfg['project']['models'][name]; p=inside(Path(cfg['paths']['root']),m['path'])
    if not p.is_file() or sha256_file(p)!=m['sha256']: raise ValueError(f'Missing or incompatible checkpoint: {p}; supply verified baseline weights')
    return p

def repo_path(cfg,name):
    commit=cfg['project']['software'][name+'_commit']
    if len(commit)!=40 or any(c not in '0123456789abcdef' for c in commit): raise ValueError('Full commit required')
    return Path(cfg['paths']['external_root'])/(REPOS[name][0]+'-'+commit)

def prepare_repo(cfg,name):
    p=repo_path(cfg,name); p.parent.mkdir(parents=True,exist_ok=True)
    if not p.exists():
        subprocess.run(['git','clone','--no-checkout',REPOS[name][1],str(p)],check=True)
        subprocess.run(['git','-C',str(p),'checkout','--detach',cfg['project']['software'][name+'_commit']],check=True)
        subprocess.run(['git','-C',str(p),'submodule','update','--init','--recursive'],check=True)
    if git_revision(p)[0]!=cfg['project']['software'][name+'_commit']: raise ValueError('Repository revision mismatch')
    return p

def read_disk(cfg,path):
    path=Path(path).resolve(); store=ArtifactStore(cfg['paths']['artifact_root']); spec=json.loads((path/'manifest.json').read_text())['identity']
    if spec['stage']!='disk_map' or spec['scene']!=cfg['scene']['scene'] or spec['calibration_sha256']!=cfg['calibration_sha256'] or spec['parameters']!=cfg['experiment']['disk_mapping'] or store.path(spec)!=path: raise ValueError('Incompatible DISK map')
    token=store.verify(spec,DISK_REQUIRED)
    if not token: raise ValueError('Invalid DISK map')
    old=json.loads((path/'resolved_config.json').read_text())
    if old['experiment']['split']!=cfg['experiment']['split'] or old['scene']!=cfg['scene']: raise ValueError('Incompatible upstream split/scene')
    images=Path(cfg['paths']['files']['images_dir'])
    for n,h in spec['inputs']['reference_images'].items():
        if sha256_file(inside(images,n))!=h: raise ValueError('Reference image changed: '+n)
    return token

def options(cfg,refs):
    s=cfg['experiment']['superpoint_mapping']; opts=sp.fixed_options(); opts.load_all_images=True; opts.extract_colors=False; opts.constant_cameras={im.camera_id for im in refs}; opts.random_seed=s['seed']; opts.triangulation.ignore_two_view_tracks=False
    # The baseline snapshot includes all defaults; reject unsupported changes rather than silently ignore them.
    actual=json.loads(json.dumps(opts.todict(),default=str)); expected=s['triangulation_options']
    if actual!=expected: raise ValueError('Triangulation options differ from baseline snapshot; inspect actual options: '+str(actual))
    return opts

def build_superpoint_map(cfg,disk_path):
    import torch, pycolmap, cv2, h5py, pandas as pd
    from . import einexus
    from .data import Calibration
    token=read_disk(cfg,disk_path); s=cfg['experiment']['superpoint_mapping']; device=cfg['project']['device']
    if pycolmap.__version__!=cfg["project"]["software"]["pycolmap_sp"]: raise ValueError("Wrong PyCOLMAP version")
    if s['pixel_offset']!=.5 or s['pairs']!='exhaustive': raise ValueError('Unsupported mapping settings')
    ckpt=checkpoint(cfg,'einexus'); weights=checkpoint(cfg,'superpoint')
    repos={n:prepare_repo(cfg,n) for n in REPOS}; sys.path.insert(0,str(repos['lightglue']))
    import lightglue
    verify_import(repos['lightglue'],lightglue)
    source=pycolmap.Reconstruction(str(Path(disk_path)/'sfm_aligned')); refs=sp.registered(source); names=[im.name for im in refs]
    if names!=sorted((Path(disk_path)/'map_frames.txt').read_text().splitlines()): raise ValueError('Reference inventory mismatch')
    opts=options(cfg,refs); cam=Calibration.from_json(cfg['paths']['calibration']).camera('frame'); images=einexus.MapImages(cfg['paths']['files']['images_dir'],cam)
    torch.hub.set_dir(str(Path(cfg['paths']['checkpoint_root'])/'torch/hub')); target=Path(torch.hub.get_dir())/'checkpoints/superpoint_v1.pth'; target.parent.mkdir(parents=True,exist_ok=True); shutil.copyfile(weights,target)
    ns=einexus.prepare_einexus_imports(repos['einexus']); verify_import(repos['einexus'],sys.modules[ns['EIM'].__module__]); torch.manual_seed(s['seed']); np.random.seed(s['seed']); model,info=einexus.load_model(ns,ckpt,device=device)
    if info['missing'] or info['unexpected']: raise ValueError('Checkpoint key mismatch')
    matcher=lightglue.LightGlue(features='superpoint').eval().to(device)
    runtime=dict(python=platform.python_version(),torch=str(torch.__version__),numpy=np.__version__,pycolmap=pycolmap.__version__,opencv=cv2.__version__,cuda=torch.version.cuda,device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu',repos={n:git_revision(p) for n,p in repos.items()})
    inputs={'checkpoints':{n:sha256_file(checkpoint(cfg,n)) for n in ('einexus','superpoint')},'lightglue_weights':{p.name:sha256_file(p) for p in target.parent.glob('*superpoint*lightglue*') if p.is_file()}}
    if not inputs['lightglue_weights']: raise ValueError('Cannot fingerprint standard LightGlue weights in torch hub cache')
    impl={n:sha256_file(Path(__file__).with_name(n)) for n in ('sp_stage.py','superpoint_map.py','einexus.py','data.py','artifacts.py','dependencies.py')}; spec=identity(cfg,'superpoint_map',inputs=inputs,implementation=impl,runtime=runtime,dependencies={'disk_map':token}); store=ArtifactStore(cfg['paths']['artifact_root'])
    if cfg['project']['reuse'] and store.verify(spec,REQUIRED): print('Reusing verified SuperPoint map'); return store.path(spec)
    a,b=names[:2]; m,_=sp.standard_match(matcher,sp.extract(model,images.get(a),s['top_k']),sp.extract(model,images.get(b),s['top_k'])); print('Smoke matches:',int((m>=0).sum()))
    tmp=store.begin(spec); pairs=list(itertools.combinations(names,2)); (tmp/'pairs.txt').write_text(''.join(f'{a} {b}\n' for a,b in pairs))
    from tqdm.auto import tqdm
    with h5py.File(tmp/'features.h5','w') as h:
        for n in tqdm(names,desc='Features'):
            g=h.create_group(n)
            for k,v in sp.extract(model,images.get(n),s['top_k']).items(): g[k]=v
    with h5py.File(tmp/'features.h5','r') as h,h5py.File(tmp/'matches.h5','w') as out:
        for i,(a,b) in enumerate(tqdm(pairs,desc='Matching')):
            m,v=sp.standard_match(matcher,sp.read_features(h,a),sp.read_features(h,b)); g=out.create_group(str(i)); g.attrs['image0']=a; g.attrs['image1']=b; g['matches0']=m; g['matching_scores0']=v
    with h5py.File(tmp/'features.h5','r') as h,h5py.File(tmp/'matches.h5','r') as m:
        seed=sp.seed_model(source,h,cam,tmp/'seed'); sp.make_database(seed,h,m,tmp/'database.db',pairs)
    pycolmap.verify_matches(str(tmp/'database.db'),str(tmp/'pairs.txt')); ids={im.name:im.image_id for im in sp.registered(seed)}; db=pycolmap.Database.open(str(tmp/'database.db'))
    try:
        with h5py.File(tmp/'matches.h5','a') as h:
            for i,(a,b) in enumerate(pairs): h[str(i)]['verified_matches']=np.asarray(db.read_two_view_geometry(ids[a],ids[b]).inlier_matches,dtype=np.uint32).reshape(-1,2)
    finally: db.close()
    (tmp/'sfm').mkdir(); rec=pycolmap.triangulate_points(seed,str(tmp/'database.db'),cfg['paths']['files']['images_dir'],str(tmp/'sfm'),clear_points=True,options=opts,refine_intrinsics=False); rec.write(str(tmp/'sfm')); rec=pycolmap.Reconstruction(str(tmp/'sfm'))
    with h5py.File(tmp/'features.h5','r') as h: stats=sp.validate(source,rec,h,cam,tmp/'associations.h5')
    stats.to_csv(tmp/'reference_stats.csv',index=False); pts=list(rec.points3D.values()); errors=np.array([p.error for p in pts]); tracks=np.array([len(p.track.elements) for p in pts]); assert np.isfinite(errors).all() and np.isfinite([p.xyz for p in pts]).all()
    summary=dict(n_references=len(names),n_pairs=len(pairs),n_points=len(pts),n_observations=int(stats.observations.sum()),mean_point_error_px=float(errors.mean()),median_point_error_px=float(np.median(errors)),mean_track_length=float(tracks.mean()),median_track_length=float(np.median(tracks)),association_rate=float(stats.observations.sum()/stats.keypoints.sum()),zero_observation_references=stats.loc[stats.observations==0,'name'].tolist())
    (tmp/'map_summary.json').write_text(json.dumps(summary,indent=2)); (tmp/'map_config.json').write_text(json.dumps(dict(status='complete',identity=spec,reference_names=names,disk_path=str(disk_path)),indent=2)); return store.complete(spec,tmp,REQUIRED,resolved_config=cfg)

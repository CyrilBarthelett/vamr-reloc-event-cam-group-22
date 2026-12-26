"""Pipeline step 2: build the 3D map from ordinary images.

WHAT IT DOES
`build_disk_map(cfg, split_path)`:
  1. finds distinctive points in every map image (DISK features);
  2. matches all pairs of map images (LightGlue);
  3. computes camera poses and 3D points from the matches (structure from motion, hloc);
  4. moves, rotates and scales the map onto the ground truth. Images alone do not give the
     real size of a scene; after this step, distances are in metres;
  5. measures how well the map fits the ground truth.

INPUT   the split artifact, the map images and the calibration; a GPU is recommended
OUTPUT  artifacts/<scene>/disk_map/<fingerprint>/, in particular
  sfm_aligned/                the map (COLMAP format)
  alignment.json              the transformation and its remaining errors
  reference_errors.csv        error of every map image
  rotation_correction.json    constant rotation offset of the ground truth, estimated from
                              the map images and used for the "corrected" results
  map_summary.json            number of images and 3D points, reprojection error

OTHER FUNCTIONS
  umeyama       best scale, rotation and shift between two sets of points
  pose_errors   distance and angle between estimated and true poses
  read_split    checks a split artifact before it is used; also called by later steps

This map provides the camera poses for the SuperPoint map (sp_stage.py), which is the one
used for localization.
RUN IT WITH  scripts/build_disk_map.py
"""
import json, platform, subprocess, os
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation as Rot
from .config import sha256_file, inside
from .artifacts import ArtifactStore, identity, digest
from .data import GroundTruth, load_frames, legacy_view
from .evaluate import rotation_correction_from_map_poses, save_rotation_correction
from .prepare import REQUIRED as SPLIT_REQUIRED
from .dependencies import git_revision, hloc_path, verify_import

REQUIRED = ['features_map.h5','sfm_aligned/images.bin','sfm_aligned/cameras.bin','sfm_aligned/points3D.bin','sfm_aligned/rigs.bin','sfm_aligned/frames.bin','map_frames.txt','alignment.json','map_summary.json','rotation_correction.json','reference_errors.csv']

def umeyama(src,dst):
    src,dst=np.asarray(src,float),np.asarray(dst,float)
    if src.shape!=dst.shape or src.ndim!=2 or src.shape[1]!=3 or len(src)<3 or not np.isfinite(src).all() or not np.isfinite(dst).all(): raise ValueError('Invalid alignment centers')
    S,D=src-src.mean(0),dst-dst.mean(0)
    if min(np.linalg.matrix_rank(S),np.linalg.matrix_rank(D))<2: raise ValueError('Degenerate alignment centers')
    U,sig,Vt=np.linalg.svd(D.T@S/len(src)); W=np.eye(3)
    if np.linalg.det(U)*np.linalg.det(Vt)<0: W[2,2]=-1
    R=U@W@Vt; s=float(np.trace(np.diag(sig)@W)/S.var(0).sum()); t=dst.mean(0)-s*R@src.mean(0)
    if not np.isfinite(s) or s<=0: raise ValueError('Invalid alignment scale')
    return s,R,t

def pose_errors(centers, rotations_cw, gt_centers, gt_rotations_wc):
    return np.linalg.norm(centers-gt_centers,axis=1), np.degrees(Rot.from_matrix(gt_rotations_wc.transpose(0,2,1)@rotations_cw.transpose(0,2,1)).magnitude())

def read_split(cfg,path):
    store=ArtifactStore(cfg['paths']['artifact_root']); path=Path(path).resolve()
    m=json.loads((path/'manifest.json').read_text()); spec=m['identity']
    if spec['stage']!='split' or spec['scene']!=cfg['scene']['scene'] or spec['calibration_sha256']!=cfg['calibration_sha256'] or spec['parameters']['split']!=cfg['experiment']['split'] or spec['parameters']['events']!=cfg['scene']['events'] or spec['parameters']['files']!=cfg['scene']['files'] or spec['parameters']['ground_truth_convention']!=cfg['scene']['ground_truth_convention'] or store.path(spec)!=path: raise ValueError('Incompatible split; run scene preparation')
    token=store.verify(spec,SPLIT_REQUIRED)
    if not token: raise ValueError('Invalid split artifact')
    files=cfg['paths']['files']
    for k in ('frame_timestamps','ground_truth'):
        if sha256_file(files[k])!=spec['inputs'][k]: raise ValueError('Dataset metadata changed; prepare scene again')
    refs=[x.strip() for x in (path/'map_frames.txt').read_text().splitlines() if x.strip() and not x.startswith('#')]
    queries=set(pd.read_csv(path/'queries.csv',comment='#')['name'])
    if len(refs)<3 or len(set(refs))!=len(refs) or set(refs)&queries: raise ValueError('Invalid reference/query separation')
    return refs,token

def build_disk_map(cfg,split_path):
    os.environ.setdefault("TORCH_HOME", str(Path(cfg["paths"]["checkpoint_root"])/"torch"))
    import h5py, torch, pycolmap, hloc, scipy
    from hloc import extract_features, match_features, pairs_from_exhaustive, reconstruction
    refs,token=read_split(cfg,split_path)
    settings=cfg['experiment']['disk_mapping']; root=hloc_path(cfg)
    verify_import(root, hloc)
    commit,subs=git_revision(root)
    expected=cfg['project']['software']['hloc_commit']
    if expected and expected!=commit: raise ValueError('hloc revision mismatch')
    if settings['pairs']!='exhaustive' or settings['alignment']!='umeyama_camera_centers': raise ValueError('Unsupported mapping settings')
    feature_conf=extract_features.confs[settings['features']]; matcher_conf=match_features.confs[settings['matcher']]
    images=Path(cfg['paths']['files']['images_dir']); inputs={'reference_images':{n:sha256_file(inside(images,n)) for n in refs}}
    impl={n:sha256_file(Path(__file__).with_name(n)) for n in ('mapping.py','evaluate.py','data.py','config.py','artifacts.py','dependencies.py')}
    runtime=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,pandas=pd.__version__,h5py=h5py.__version__,torch=str(torch.__version__),pycolmap=pycolmap.__version__,hloc_commit=commit,submodules=subs,feature_conf=feature_conf,matcher_conf=matcher_conf,cuda=torch.version.cuda,device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')
    spec=identity(cfg,'disk_map',inputs=inputs,implementation=impl,runtime=runtime,dependencies={'split':token}); store=ArtifactStore(cfg['paths']['artifact_root'])
    if cfg['project']['reuse'] and store.verify(spec,REQUIRED): print('Reusing verified DISK map'); return store.path(spec)
    tmp=store.begin(spec); work=tmp/'work'; work.mkdir()
    features=tmp/'features_map.h5'; pairs=work/'pairs-sfm.txt'; matches=work/'matches-sfm.h5'
    extract_features.main(feature_conf,images,image_list=refs,feature_path=features,overwrite=True)
    pairs_from_exhaustive.main(pairs,image_list=refs)
    match_features.main(matcher_conf,pairs,features=features,matches=matches,overwrite=True)
    cam=json.loads(Path(cfg['paths']['calibration']).read_text())['cameras']['frame']
    model=reconstruction.main(work/'sfm_raw',images,pairs,features,matches,camera_mode=pycolmap.CameraMode.SINGLE,image_list=refs,image_options={'camera_model':cam['colmap_model'],'camera_params':','.join(f'{v:.12g}' for v in cam['params'])},mapper_options={'ba_refine_focal_length':not settings['fixed_intrinsics'],'ba_refine_principal_point':False,'ba_refine_extra_params':not settings['fixed_intrinsics']})
    # hloc lets COLMAP write its log into the map folder. Close that file: Windows does not
    # allow renaming a folder with an open file, which is the last step of saving the map.
    pycolmap.logging.set_log_destination(pycolmap.logging.INFO,'')
    if model is None: raise RuntimeError('SfM failed')
    registered={model.images[i].name:model.images[i] for i in model.reg_image_ids()}; names=sorted(registered)
    if not set(names)<=set(refs): raise ValueError('Unexpected registered image')
    frames=load_frames(legacy_view(cfg)); times=frames.set_index('filename')['t_ref_s']; gt=GroundTruth.from_file(cfg['paths']['files']['ground_truth'])
    G,Q=gt.at(np.array([times[n] for n in names])); E=np.array([registered[n].projection_center() for n in names]); s,R,t=umeyama(E,G)
    model.transform(pycolmap.Sim3d(s,pycolmap.Rotation3d(R),t))
    registered={model.images[i].name:model.images[i] for i in model.reg_image_ids()}
    def rcw(im): return (im.cam_from_world() if callable(im.cam_from_world) else im.cam_from_world).rotation.matrix()
    C=np.array([registered[n].projection_center() for n in names]); Rc=np.array([rcw(registered[n]) for n in names]); te,re=pose_errors(C,Rc,G,Rot.from_quat(Q).as_matrix())
    out=tmp/'sfm_aligned'; out.mkdir(); model.write(str(out)); reload=pycolmap.Reconstruction(str(out))
    if len(reload.reg_image_ids())!=len(names) or len(reload.points3D)==0: raise ValueError('Invalid saved reconstruction')
    with h5py.File(features,'r') as f:
        if set(f.keys())!=set(refs): raise ValueError('Feature inventory mismatch')
    if settings['fixed_intrinsics']:
        for c in reload.cameras.values():
            if not np.allclose(c.params,cam['params'],rtol=0,atol=1e-8): raise ValueError('Fixed intrinsics changed')
    T=np.eye(4); T[:3,:3]=s*R; T[:3,3]=t
    def stats(x): return dict(median=float(np.median(x)),mean=float(np.mean(x)),max=float(np.max(x)))
    alignment=dict(scene=cfg['scene']['scene'],method='Umeyama Sim(3) on camera projection centers',n_map_selected=len(refs),n_map_registered=len(names),n_aligned_frames=len(names),scale=s,R=R.tolist(),t=t.tolist(),T_gt_from_sfm_4x4=T.tolist(),ate_m={**stats(te),'rmse':float(np.sqrt(np.mean(te**2)))},rot_err_deg=stats(re))
    (tmp/'alignment.json').write_text(json.dumps(alignment,indent=2)); (tmp/'map_frames.txt').write_text('\n'.join(names)+'\n')
    pd.DataFrame(dict(name=names,t_ref_s=[times[n] for n in names],err_t_m=te,err_r_deg=re)).to_csv(tmp/'reference_errors.csv',index=False)
    save_rotation_correction(rotation_correction_from_map_poses(dict(zip(names,Rc)),frames,gt),tmp/'rotation_correction.json')
    summary=dict(n_selected=len(refs),n_registered=len(names),n_points3D=len(reload.points3D),mean_reprojection_error_px=float(reload.compute_mean_reprojection_error()),missing_references=sorted(set(refs)-set(names)))
    (tmp/'map_summary.json').write_text(json.dumps(summary,indent=2)); return store.complete(spec,tmp,REQUIRED,resolved_config=cfg)

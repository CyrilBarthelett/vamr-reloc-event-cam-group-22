"""Compute the pose of one query from its features and the map.

HOW IT WORKS
  1. The query is matched with every map image. A matched feature that belongs to a 3D point
     gives a pair: position in the query <-> position in the world.
  2. `fuse` merges repeated pairs found through several map images.
  3. `solve_pose` finds the camera pose that explains most pairs (PnP with RANSAC) and
     ignores pairs that are too far off (12 px in the baseline).
  4. Every feature and every 3D point may count only once (`unique_inliers`). The pose is
     then refined with these pairs, and kept only if it did not get worse.

FUNCTIONS
  load_map            loads the SuperPoint map and its 3D points
  localize_features   runs all steps above for one query; the main function
  event_features, event_match, native_features   features and matching for events (EI-Nexus)
  project_errors      distance in pixels between projected 3D points and features
  select_map          finds a finished map in a folder

POSSIBLE STATUS
  ok                   pose found
  no_2d3d_matches      fewer than 4 different features or 3D points
  pnp_failed           no pose found
  pnp_failed_unique    fewer than 4 pairs left when each counts only once

No function here knows the ground truth, so it cannot influence a pose.
"""
from pathlib import Path
import json, time
import numpy as np
import h5py


def select_map(root, override=None):
    root=Path(root)
    paths=[root/override] if override else sorted(root.iterdir(),reverse=True)
    for p in paths:
        f=p/'map_config.json'
        if f.is_file() and json.loads(f.read_text()).get('status')=='complete':
            for name in ('sfm','features.h5','associations.h5'):
                if not (p/name).exists(): raise FileNotFoundError(p/name)
            return p,json.loads(f.read_text())
    raise RuntimeError('No completed map found')


def load_map(path, config, cam):
    import pycolmap
    from . import superpoint_map as sp
    rec=pycolmap.Reconstruction(str(path/'sfm'))
    refs={}; points={int(k):np.asarray(v.xyz) for k,v in rec.points3D.items()}
    with h5py.File(path/'features.h5') as h, h5py.File(path/'associations.h5') as a:
        for im in sp.registered(rec):
            n=im.name; f=sp.read_features(h,n); ids=a[n]['point3D_ids'][:]
            c=rec.cameras[im.camera_id]; expected=np.array(cam.params[:4]); expected[2:]+=.5
            assert np.allclose(c.params,expected,atol=1e-8,rtol=0)
            assert tuple(f['image_size'])==(cam.width,cam.height)
            assert len(ids)==len(im.points2D)==len(f['scores'])
            assert f['descriptors'].shape==(len(ids),256)
            assert np.isfinite(f['descriptors']).all()
            for j,p in enumerate(im.points2D):
                assert np.allclose(p.xy,f['keypoints_xy'][j]+.5,atol=1e-4,rtol=0)
                assert ids[j]==(int(p.point3D_id) if p.has_point3D() else -1)
                assert ids[j]==-1 or ids[j] in points
            refs[n]=(f,ids)
    assert set(refs)==set(config['reference_names']) and refs
    return rec,refs,points


def native_features(f, ordering, device):
    import torch
    xy=f['keypoints_xy']; xy=xy[:,::-1] if ordering=='yx' else xy
    pos=np.column_stack((xy,f['scores']))
    return {'sparse_positions':torch.tensor(pos,device=device)[None].float(),
            'sparse_descriptors':torch.tensor(f['descriptors'],device=device)[None].float(),
            'image_size':torch.tensor(f['image_size'][::-1].copy(),device=device)[None]}


def event_features(model, rep, mask):
    import torch
    device=next(model.parameters()).device
    r=torch.as_tensor(rep,device=device).float(); m=torch.as_tensor(mask,device=device)
    with torch.inference_mode():
        f=model.event_extractor(r[None] if r.ndim==3 else r,m[None,None])
    p=f['sparse_positions'][0].cpu().numpy(); d=f['sparse_descriptors'][0].cpu().numpy()
    order=model.event_extractor.extractor.ordering
    xy=p[:,:2][:,::-1] if order=='yx' else p[:,:2]
    return dict(keypoints_xy=xy.copy(),scores=p[:,2].copy(),descriptors=d.copy(),image_size=np.array(r.shape[-2:][::-1]))


def event_match(model,a,b):
    import torch
    device=next(model.parameters()).device
    # Direct inner matcher: same single-batch call as frozen wrapper, sparse fields only.
    with torch.inference_mode():
        out=model.matcher.matcher(native_features(a,model.event_extractor.extractor.ordering,device),native_features(b,model.image_extractor.extractor.ordering,device))
    return out['matches0'].detach().cpu().numpy().reshape(-1).astype(int),out['matching_scores0'].detach().cpu().numpy().reshape(-1)


def drop_uncertain(matches,scores,min_confidence):
    """Remove matches below the limit (-1 = no match). LightGlue does the same with 0.1."""
    return np.where(scores>=min_confidence,matches,-1),scores


def fuse(records):
    """records: (query index, point ID, confidence, reference name)."""
    groups={}
    for q,p,s,n in records:
        if p<0: continue
        g=groups.setdefault((int(q),int(p)),{})
        g[n]=max(float(s),g.get(n,-np.inf))
    keys=sorted(groups)
    return (np.asarray(keys,dtype=np.int64).reshape(-1,2),
            np.array([len(groups[k]) for k in keys]),
            np.array([max(groups[k].values()) for k in keys]),
            np.array([np.mean(list(groups[k].values())) for k in keys]),
            [sorted(groups[k]) for k in keys])


def unique_inliers(keys, errors, threshold):
    """Greedy one-to-one selection by reprojection error, deterministic tie break."""
    usedq=set(); usedp=set(); keep=np.zeros(len(keys),bool)
    for i in np.argsort(errors,kind='stable'):
        if not np.isfinite(errors[i]) or errors[i]>threshold: continue
        q,p=keys[i]
        if q not in usedq and p not in usedp:
            keep[i]=True; usedq.add(q); usedp.add(p)
    return keep


def project_errors(xy,xyz,R,t,K):
    c=xyz@R.T+t; out=np.full(len(c),np.inf); good=c[:,2]>1e-9
    pix=c[good]@K.T; out[good]=np.linalg.norm(pix[:,:2]/pix[:,2:]-xy[good],axis=1)
    return out


def solve_pose(xy,xyz,keys,cam,threshold=12.,seed=0):
    import pycolmap, cv2
    if len(set(keys[:,0]))<4 or len(set(keys[:,1]))<4: return None,None,'no_2d3d_matches'
    params=np.array(cam.params[:4],float); params[2:]+=.5
    K=cam.K.copy(); K[:2,2]+=.5; xy=np.asarray(xy,float)+.5; xyz=np.asarray(xyz,float)
    camera=pycolmap.Camera(model='PINHOLE',width=cam.width,height=cam.height,params=params)
    opts=pycolmap.AbsolutePoseEstimationOptions(); opts.ransac.max_error=threshold; opts.ransac.random_seed=seed
    ref=pycolmap.AbsolutePoseRefinementOptions(); ref.refine_focal_length=False; ref.refine_extra_params=False
    ret=pycolmap.estimate_and_refine_absolute_pose(xy,xyz,camera,opts,ref)
    if ret is None: return None,None,'pnp_failed'
    pose=ret['cam_from_world']; R=pose.rotation.matrix(); t=np.asarray(pose.translation).copy()
    errors=project_errors(xy,xyz,R,t,K); keep=unique_inliers(keys,errors,threshold)
    if keep.sum()<4: return None,keep,'pnp_failed_unique'
    # Refine only on unique correspondences; accept if support improves or equal support with lower median residual.
    rv=cv2.Rodrigues(R)[0]; tv=t.reshape(3,1).copy()
    rv,tv=cv2.solvePnPRefineLM(xyz[keep],xy[keep],K,None,rv,tv)
    R2=cv2.Rodrigues(rv)[0]; t2=tv.ravel(); e2=project_errors(xy,xyz,R2,t2,K); k2=unique_inliers(keys,e2,threshold)
    if k2.sum()>keep.sum() or (k2.sum()==keep.sum() and np.median(e2[k2])<=np.median(errors[keep])):
        R,t,errors,keep=R2,t2,e2,k2
    return dict(R_cw=R,t_cw=t,num_inliers=int(keep.sum()),num_matches_2d3d=len(keys),median_reproj_px=float(np.median(errors[keep]))),keep,'ok'


def localize_features(query,refs,points,match,cam,threshold=12.,seed=0):
    import torch
    def sync():
        if torch.cuda.is_available(): torch.cuda.synchronize()
    sync(); start=time.perf_counter(); records=[]; diagnostics=[]
    for name,(f,ids) in refs.items():
        m,s=match(query,f); m=np.asarray(m); s=np.asarray(s)
        assert m.shape==s.shape==(len(query['scores']),) and np.all((m>=-1)&(m<len(ids)))
        ix=np.flatnonzero(m>=0); valid=ix[ids[m[ix]]>=0]
        records.extend((i,ids[m[i]],s[i],name) for i in valid)
        diagnostics.append(dict(reference=name,n_matches=len(ix),n_2d3d=len(valid)))
    sync(); matched=time.perf_counter()
    keys,support,confidence,mean_conf,names=fuse(records)
    xy=query['keypoints_xy'][keys[:,0]]; xyz=np.array([points[p] for p in keys[:,1]]).reshape(-1,3)
    fused=time.perf_counter(); est,keep,status=solve_pose(xy,xyz,keys,cam,threshold,seed)
    diag=dict(n_features=len(query['scores']),n_matches=sum(d['n_matches'] for d in diagnostics),n_raw_2d3d=len(records),n_candidates=len(keys),n_unique_query=len(set(keys[:,0])),n_unique_points=len(set(keys[:,1])),matching_s=matched-start,fusion_s=fused-matched,pnp_s=time.perf_counter()-fused,median_reproj_px=est['median_reproj_px'] if est else np.nan)
    corr=dict(keypoints_px=xy,points3D_xyz=xyz,points3D_ids=keys[:,1],query_indices=keys[:,0],support=support,confidence=confidence,mean_confidence=mean_conf,supporting_references=np.array([json.dumps(n) for n in names]),inlier_mask=keep if keep is not None else np.zeros(len(keys),bool))
    if est:
        T=np.eye(4); T[:3,:3]=est['R_cw']; T[:3,3]=est['t_cw']; corr['cam_from_world']=T
    return est,status,diag,diagnostics,corr

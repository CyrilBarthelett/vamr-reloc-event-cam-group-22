"""Building blocks for the SuperPoint map (called by sp_stage.py).

FUNCTIONS
  extract          SuperPoint features of one image
  standard_match   matches the features of two images with LightGlue
  seed_model       empty map that has the known camera poses but no 3D points yet
  make_database    writes features and matches in the format COLMAP needs
  fixed_options    COLMAP settings that keep camera poses and focal length fixed
  validate         checks that the poses did not change, and lists the 3D point of every
                   feature
  registered, pose, read_features   small helpers
`extract` and `standard_match` are also used to localize WP1 and WP2 queries, so map and
queries are treated in the same way.

THE HALF-PIXEL SHIFT
OpenCV puts the centre of the first pixel at 0, COLMAP at 0.5. We therefore add 0.5 when
data goes to COLMAP. Forgetting it causes a small error in every pose.

ORIGINAL NOTE
Fixed-pose SuperPoint map construction. No query poses or event data used.
Native features use OpenCV integer pixel centers; COLMAP observations AND principal
points are shifted +0.5. Future PnP must use the same conversion for query cameras.
"""
from pathlib import Path
import hashlib, json, itertools
import numpy as np
import h5py


def sha256(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def pose(im):
    p = im.cam_from_world
    return p() if callable(p) else p


def registered(rec):
    return sorted((im for im in rec.images.values() if (im.has_pose() if callable(im.has_pose) else im.has_pose)), key=lambda im: im.name)


def extract(model, gray, budget=1024):
    import torch
    ex = model.image_extractor.extractor
    ex.detection_top_k = budget
    with torch.inference_mode():
        f = model.image_extractor(torch.tensor(gray, dtype=torch.float32, device=next(model.parameters()).device)[None,None])
    p = f['sparse_positions'][0].cpu().numpy()
    d = f['sparse_descriptors'][0].cpu().numpy()
    xy = p[:, :2][:, ::-1] if ex.ordering == 'yx' else p[:, :2]
    assert 0 < len(p) <= budget and d.shape == (len(p),256)
    assert np.isfinite(p).all() and np.isfinite(d).all()
    return dict(keypoints_xy=xy.astype('float32'), descriptors=d.astype('float32'), scores=p[:,2].astype('float32'), image_size=np.array(gray.shape[::-1], dtype='int32'))


def read_features(h, name):
    return {k:v[:] for k,v in h[name].items()}


def standard_match(matcher, a, b):
    import torch
    device = next(matcher.parameters()).device
    def adapt(f):
        return {k:torch.as_tensor(f[v], device=device).float()[None] for k,v in [('keypoints','keypoints_xy'),('descriptors','descriptors'),('image_size','image_size')]}
    with torch.inference_mode():
        out = matcher({'image0':adapt(a),'image1':adapt(b)})
    m = out['matches0'][0].cpu().numpy().astype('int32')
    s = out['matching_scores0'][0].cpu().numpy().astype('float32')
    assert len(m)==len(a['scores']) and np.all((m>=-1)&(m<len(b['scores'])))
    return m,s


def seed_model(source, features, cam, directory):
    """Single-camera EDS reconstruction; legacy text import creates trivial rigs/frames."""
    import pycolmap
    from scipy.spatial.transform import Rotation
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    # Rebuild only our text seed; refuse ambiguous binary models.
    if any(directory.glob("*.bin")):
        raise FileExistsError(f"Binary model already exists in {directory}")
    refs = registered(source)
    assert len({im.camera_id for im in refs}) == 1, 'Only single-camera source supported'
    cid = refs[0].camera_id
    params = np.array(cam.params[:4],float); params[2:] += .5
    (directory/'cameras.txt').write_text(f'{cid} PINHOLE {cam.width} {cam.height} '+ ' '.join(map(str,params))+'\n')
    with open(directory/'images.txt','w') as f:
        for im in refs:
            p=pose(im); q=Rotation.from_matrix(p.rotation.matrix()).as_quat()[[3,0,1,2]]
            f.write(f'{im.image_id} '+ ' '.join(map(str,np.r_[q,p.translation]))+f' {cid} {im.name}\n')
            xy=features[im.name]['keypoints_xy'][:]+.5
            f.write(' '.join(f'{x:.9f} {y:.9f} -1' for x,y in xy)+'\n')
    (directory/'points3D.txt').write_text('')
    return pycolmap.Reconstruction(str(directory))


def make_database(seed, features, matches, path, pairs):
    import pycolmap
    # Build in a fresh sibling database; publish only after successful writes.
    path = Path(path)
    tmp = path.with_name(path.name + ".building")
    for suffix in ("", "-wal", "-shm", "-journal"):
        Path(str(tmp) + suffix).unlink(missing_ok=True)
    db=pycolmap.Database.open(str(tmp))
    try:
        for c in seed.cameras.values(): db.write_camera(c, use_camera_id=True)
        for rig in seed.rigs.values(): db.write_rig(rig, use_rig_id=True)
        # COLMAP 4.x requires the frame and its DataId association first.
        for frame in seed.frames.values(): db.write_frame(frame, use_frame_id=True)
        for im in registered(seed):
            db.write_image(im, use_image_id=True)
            db.write_keypoints(im.image_id, np.ascontiguousarray(features[im.name]['keypoints_xy'][:]+.5, dtype=np.float32))
        ids={im.name:im.image_id for im in registered(seed)}
        for i,(a,b) in enumerate(pairs):
            m=matches[str(i)]['matches0'][:]; ix=np.flatnonzero(m>=0)
            db.write_matches(ids[a],ids[b],np.column_stack((ix,m[ix])).astype('uint32'))
    finally: db.close()
    # A previous failed Cell 8 may have left a partial database.
    # No other connection should be open when replacing it.
    for suffix in ("-wal", "-shm", "-journal"):
        if Path(str(path) + suffix).exists():
            raise RuntimeError(f"Close existing database connections and remove stale sidecars: {path}{suffix}")
    tmp.replace(path)


def fixed_options():
    import pycolmap
    opts=pycolmap.IncrementalPipelineOptions()
    # Fail closed if the installed API does not expose fixed existing poses.
    if hasattr(opts,'fix_existing_frames'): opts.fix_existing_frames=True
    elif hasattr(opts,'fix_existing_images'): opts.fix_existing_images=True
    else: raise RuntimeError('No fixed-existing-pose option exposed; inspect PyCOLMAP API before continuing')
    for k in ('ba_refine_focal_length','ba_refine_principal_point','ba_refine_extra_params','ba_refine_sensor_from_rig'):
        if hasattr(opts,k): setattr(opts,k,False)
    return opts


def validate(source, rec, features, cam, association_path=None):
    import pandas as pd
    old={im.name:im for im in registered(source)}; new={im.name:im for im in registered(rec)}
    assert old.keys()==new.keys()
    expected=np.array(cam.params[:4],float); expected[2:]+=.5
    rows=[]; assoc={}
    for name,im in new.items():
        p,q=pose(old[name]),pose(im)
        assert np.allclose(p.rotation.matrix(),q.rotation.matrix(),atol=1e-8,rtol=0),name
        assert np.allclose(p.translation,q.translation,atol=1e-7,rtol=0),name
        c=rec.cameras[im.camera_id]; assert np.allclose(c.params,expected,atol=1e-8,rtol=0)
        assert (c.width,c.height)==(cam.width,cam.height)
        xy=features[name]['keypoints_xy'][:]+.5
        assert len(im.points2D)==len(xy)
        ids=np.full(len(xy),-1,dtype=np.int64)
        for j,pt in enumerate(im.points2D):
            assert np.allclose(pt.xy,xy[j],atol=1e-4,rtol=0),(name,j)
            if pt.has_point3D():
                pid=int(pt.point3D_id); assert pid in rec.points3D
                assert any(e.image_id==im.image_id and e.point2D_idx==j for e in rec.points3D[pid].track.elements)
                ids[j]=pid
        assoc[name]=ids
        rows.append(dict(name=name,keypoints=len(ids),observations=int((ids>=0).sum()),association_rate=float((ids>=0).mean())))
    assert len(rec.points3D)>0,'Empty map'
    if association_path:
        with h5py.File(association_path,'w') as h:
            for name,ids in assoc.items():
                g=h.create_group(name); g['point3D_ids']=ids; g['has_point3D']=ids>=0
        with h5py.File(association_path,'r') as h:
            for name,ids in assoc.items(): assert np.array_equal(h[name]['point3D_ids'][:],ids)
    return pd.DataFrame(rows)

"""Look at a new EDS scene before building a map from it (for E01 and E09).

WHY
A new scene can differ from 01_peanuts_light in length, speed, lighting or calibration. It
is cheaper to notice a problem here than after hours of computing.

FUNCTIONS
  discover         lists the scene folders in the dataset folder
  scene_template   creates settings for a new scene, based on 01_peanuts_light
  inspect          measures number of images and events, time ranges, speed, brightness and
                   contrast, and shows how the scene would be split
  save_scene       writes config/scenes/<scene>.yaml. It needs confirmed=True: first check
                   the calibration, the time units and the meaning of the ground truth.

`inspect` only reads the dataset and needs no GPU. Brightness here means the image values,
not the real light level, because the camera adapts its exposure.
USED IN  notebooks/08_WP4_dataset_inspection.ipynb
"""
from pathlib import Path
from copy import deepcopy
import json
import numpy as np
import yaml
from PIL import Image
from scipy.spatial.transform import Rotation
from .config import read_yaml,safe_name,inside
from .data import load_frames,GroundTruth,EventStore,legacy_view
from .split import make_split

def discover(root):
    root=Path(root); p=read_yaml(root/'config/project.yaml'); d=(root/p['dataset_root']).resolve()
    return sorted(x.name for x in d.iterdir() if x.is_dir())

def scene_template(root,scene,dataset_dir,calibration):
    s=deepcopy(read_yaml(Path(root)/'config/scenes/01_peanuts_light.yaml'))
    s.update(scene=safe_name(scene),dataset_dir=dataset_dir,calibration=calibration)
    return s

def save_scene(root,s,*,confirmed=False):
    if not confirmed: raise ValueError('Confirm calibration, timestamp units and pose convention first')
    root=Path(root); path=root/'config/scenes'/f'{safe_name(s["scene"])}.yaml'
    if path.exists():
        if read_yaml(path)!=s: raise FileExistsError(path)
    else: path.write_text(yaml.safe_dump(s,sort_keys=False))
    return path

def inspect(root,s,map_step=40,max_images=30):
    root=Path(root); p=read_yaml(root/'config/project.yaml'); e=read_yaml(root/'config/experiments/baseline.yaml'); e['split']['map_step']=map_step
    d=inside((root/p['dataset_root']).resolve(),s['dataset_dir']); files={k:str(inside(d,v)) for k,v in s['files'].items()}; cal=inside(root,s['calibration'])
    cfg={'paths':{'files':files,'calibration':str(cal)},'scene':s,'experiment':e}; v=legacy_view(cfg)
    frames=load_frames(v); gt=GroundTruth.from_file(files['ground_truth']); dt=np.diff(gt.t)
    speed=np.linalg.norm(np.diff(gt.pos,axis=0),axis=1)/dt; r=Rotation.from_quat(gt.quat); angular=(r[:-1].inv()*r[1:]).magnitude()*180/np.pi/dt
    ec=s['events']; ev=EventStore(Path(files['events']),first_frame_t_s=float(frames.t_frame_s.iloc[0]),time_unit=ec['time_unit'],time_offset_s=ec['time_offset_s'],index_step=ec['index_step'])
    try:
        split=make_split(frames,gt,e['split'],(ev.t0_s,ev.t1_s)); event_info=dict(count=ev.n,start=ev.t0_s,end=ev.t1_s)
    finally: ev.close()
    camera=json.loads(cal.read_text())['cameras']['frame']; stats=[]
    for i in np.unique(np.linspace(0,len(frames)-1,min(max_images,len(frames)),dtype=int)):
        with Image.open(Path(files['images_dir'])/frames.filename.iloc[i]) as im:
            if im.size!=(camera['width'],camera['height']): raise ValueError('Frame resolution disagrees with calibration')
            a=np.asarray(im.convert('L')); stats.append((float(a.mean()),float(a.std())))
    return dict(frames=len(frames),frame_duration_s=float(frames.t_ref_s.iloc[-1]-frames.t_ref_s.iloc[0]),events=event_info,gt_range=[gt.t0,gt.t1],median_speed_m_s=float(np.median(speed)),median_angular_deg_s=float(np.median(angular)),sampled_images=len(stats),mean_brightness=float(np.mean(stats,axis=0)[0]),mean_contrast=float(np.mean(stats,axis=0)[1]),split_summary=split.summary(),calibration=str(cal))

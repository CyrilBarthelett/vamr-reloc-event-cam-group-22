"""Pipeline step 1: prepare a scene.

WHAT IT DOES
`prepare_scene(cfg)` fingerprints the dataset files, loads the scene (data.py), chooses the
map images and queries (split.py) and saves the result as a "split" artifact.

INPUT   the dataset of one scene and the settings; no GPU needed
OUTPUT  artifacts/<scene>/split/<fingerprint>/
  queries.csv           the queries used by all methods
  map_frames.txt        the images used to build the map
  dropped_queries.csv   queries left out, with the reason
  split.json            summary of the split
  frames.csv            all images and their role
  scene_summary.json    number of events, time ranges and calibration checks

All later steps need this folder. If the same split already exists, it is reused.
RUN IT WITH  scripts/prepare_scene.py
"""
from pathlib import Path
import json, platform
import numpy as np
import pandas as pd
import scipy, h5py
from .config import sha256_file
from .artifacts import ArtifactStore, identity, digest
from .data import load_scene
from .split import make_split, save_split

REQUIRED = ['queries.csv','map_frames.txt','dropped_queries.csv','split.json','frames.csv','scene_summary.json']

def prepare_scene(cfg):
    files = cfg['paths']['files']
    inputs = {k: sha256_file(v) for k,v in files.items() if k != 'images_dir' and Path(v).is_file()}
    for k in ('frame_timestamps','ground_truth','events'):
        if k not in inputs: raise FileNotFoundError(files[k])
    inputs['image_inventory'] = digest(sorted(p.name for p in Path(files['images_dir']).iterdir() if p.suffix.lower() in ('.png','.jpg','.jpeg')))
    impl = {name:sha256_file(Path(__file__).with_name(name)) for name in ('data.py','split.py','prepare.py','config.py','artifacts.py')}
    runtime = dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,h5py=h5py.__version__)
    spec = identity(cfg,'split',inputs=inputs,implementation=impl,runtime=runtime)
    store = ArtifactStore(cfg['paths']['artifact_root'])
    if cfg['project']['reuse'] and store.verify(spec,REQUIRED): return store.path(spec)
    if store.path(spec).exists(): raise FileExistsError('Existing artifact: verify or explicitly quarantine before rebuilding')
    scene = load_scene(cfg)
    try:
        ev = scene.events
        split = make_split(scene.frames,scene.gt,cfg['experiment']['split'],(ev.t0_s,ev.t1_s))
        tmp = store.begin(spec)
        save_split(split,tmp)
        split.frames.to_csv(tmp/'frames.csv',index=False,float_format='%.9f')
        summary = dict(event_count=ev.n,event_unit=ev.unit,event_range_s=[ev.t0_s,ev.t1_s],gt_range_s=[scene.gt.t0,scene.gt.t1],timestamp_check=scene.frames.attrs['timestamp_check'],extrinsic_rotation_deg=scene.calib.extrinsic_rotation_deg,extrinsic_translation_mm=scene.calib.extrinsic_translation_mm)
        (tmp/'scene_summary.json').write_text(json.dumps(summary,indent=2))
        return store.complete(spec,tmp,REQUIRED,resolved_config=cfg)
    finally: scene.events.close()

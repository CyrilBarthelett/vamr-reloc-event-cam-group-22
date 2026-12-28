"""Load and check all settings before anything expensive starts.

WHAT IT DOES
`load_config(root, experiment, scene)` combines three files into one dictionary:
  config/project.yaml              folders, external code versions, network weights
  config/scenes/<scene>.yaml       where the files of one scene are, and their conventions
  config/experiments/<name>.yaml   the settings of the methods (baseline.yaml by default)
The experiment file names its scene. If `scene` is given, it is used instead.
It also reads the camera calibration, turns all paths into absolute paths and stops with a
ConfigError if a value is missing or makes no sense.

RESULT
A dictionary with 'project', 'scene', 'experiment', 'paths' and 'calibration_sha256'.
All other files receive it as `cfg`.

SMALL HELPERS USED EVERYWHERE
  safe_name     allows only simple names, so a name can safely be used as a folder
  read_yaml     reads one YAML file
  inside        builds a path and refuses to leave the given folder
  sha256_file   fingerprint of a file, used to notice when its content changes

This file never opens the dataset and does not need a GPU.
"""
from pathlib import Path
import re, json, hashlib, math
import yaml

class ConfigError(ValueError): pass

def safe_name(value):
    if not isinstance(value,str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*',value):
        raise ConfigError(f'Invalid identifier: {value!r}')
    return value

def read_yaml(path):
    try:
        obj=yaml.safe_load(path.read_text())
        if not isinstance(obj,dict): raise ConfigError(f'Expected mapping: {path}')
        return obj
    except (OSError,yaml.YAMLError) as exc: raise ConfigError(f'{path}: {exc}') from exc

def inside(root, value):
    p=(root/value).resolve()
    if not p.is_relative_to(root.resolve()): raise ConfigError(f'Path escapes root: {value}')
    return p

def sha256_file(path):
    with open(path,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def load_config(root, experiment='baseline', scene=None):
    root=Path(root).resolve(); p=read_yaml(root/'config/project.yaml'); e=read_yaml(root/'config/experiments'/f'{safe_name(experiment)}.yaml')
    if scene is not None: e['scene']=safe_name(scene)
    try:
        name=safe_name(e['scene']); s=read_yaml(root/'config/scenes'/f'{name}.yaml')
        if s['scene']!=name or p['schema_version']!=1: raise ConfigError('Scene/schema mismatch')
        for key in ('split','limits','disk_mapping','superpoint_mapping','e2vid','einexus','localization','evaluation'): 
            if not isinstance(e[key],dict): raise ConfigError(f'Expected mapping: {key}')
        def positive(v): return isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v) and v>0
        if type(e['split']['map_step']) is not int or e['split']['map_step']<2: raise ConfigError('map_step must be integer >=2')
        if e['split']['query_selection'] not in ('time_midpoint','index_midpoint','all_non_map'): raise ConfigError('Invalid query selection')
        for k in ('min_history_s','min_future_s'):
            if not positive(e['split'][k]) and e['split'][k]!=0: raise ConfigError(k)
        for k in ('top_k',):
            if type(e['superpoint_mapping'][k]) is not int or not positive(e['superpoint_mapping'][k]) or e['localization'][k]!=e['superpoint_mapping'][k]: raise ConfigError('Feature budgets must agree and be positive integers')
        if e['localization']['query_mode'] not in ('frames','e2vid','events'): raise ConfigError('Invalid query mode')
        if not all(positive(v) for v in e['localization']['ransac_max_error_px'].values()): raise ConfigError('Invalid RANSAC threshold')
        if e['e2vid']['window_mode'] not in ('count','time') or e['e2vid']['t_ref_mode'] not in ('center','end'): raise ConfigError('Invalid E2VID window')
        if not positive(e['e2vid']['n_events'] if e['e2vid']['window_mode']=='count' else e['e2vid']['t_ms']): raise ConfigError('Invalid E2VID window size')
        if type(e['e2vid']['warmup_windows']) is not int or e['e2vid']['warmup_windows']<0: raise ConfigError('Invalid warmup')
        w=e['einexus']['windows'][e['einexus']['window']]
        for w in e['einexus']['windows'].values():
            if w['anchor'] not in ('center','end') or w['mode'] not in ('time','count') or not positive(w['duration_ms'] if w['mode']=='time' else w['n_events']): raise ConfigError('Invalid EI-Nexus window')
            c=w.get('min_confidence',0)
            if (c!=0 and not positive(c)) or c>=1: raise ConfigError('min_confidence must be from 0 to below 1')
        if not e['evaluation']['recall_thresholds'] or not all(len(t)==2 and all(positive(v) for v in t) for t in e['evaluation']['recall_thresholds']): raise ConfigError('Invalid recall thresholds')
        dataset_root=(root/p['dataset_root']).resolve(); dataset=inside(dataset_root,s['dataset_dir']); cal=inside(root,s['calibration'])
        files={k:str(inside(dataset,v)) for k,v in s['files'].items()}
        paths={'root':str(root),'dataset':str(dataset),'calibration':str(cal),'artifact_root':str(inside(root,p['artifact_root'])),'checkpoint_root':str(inside(root,p['checkpoint_root'])),'external_root':str(inside((root/p['local_cache_root']).resolve(),p['external_root'])),'cache_root':str((root/p['local_cache_root']).resolve()/name),'files':files}
        for model in p['models'].values(): inside(root,model['path'])
        calibration=json.loads(cal.read_text())
        for cam in ('frame','event'):
            c=calibration['cameras'][cam]
            if c['colmap_model']!='OPENCV' or len(c['params'])!=8 or not all(math.isfinite(v) for v in c['params']) or not all(positive(c[k]) for k in ('width','height')): raise ConfigError('Invalid camera calibration')
        for k in ('T_frame_from_event','T_event_from_frame'):
            if len(calibration[k])!=4 or any(len(row)!=4 or not all(math.isfinite(v) for v in row) for row in calibration[k]): raise ConfigError('Invalid extrinsics')
        return {'project':p,'scene':s,'experiment':e,'paths':paths,'calibration_sha256':sha256_file(cal)}
    except (KeyError,TypeError,OSError,ValueError) as exc:
        if isinstance(exc,ConfigError): raise
        raise ConfigError(f'Invalid configuration: {exc}') from exc

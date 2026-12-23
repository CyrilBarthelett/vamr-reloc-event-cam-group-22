"""Turn a list of values to test into complete experiment settings.

WHY
An experiment changes only one or a few settings of the baseline. Its YAML file therefore
lists only the differences. This file fills in everything else.

FUNCTIONS
  expand        reads an experiment file and returns one complete set of settings for every
                scene and variant. Unknown setting names and duplicate labels are refused, so
                a typing mistake cannot silently run the baseline instead.
  materialize   saves one such set as config/experiments/wp4_<fingerprint>.yaml, because the
                pipeline loads settings from files, and then loads and checks it

EXAMPLE of a variant
  - label: '15000'
    set:
      e2vid.n_events: 15000      # section e2vid, setting n_events

The experiment file is experiments/EXX_*/config.yaml, or a file in config/wp4/ for
notebook 09. The baseline settings are never changed.
"""
from pathlib import Path
from copy import deepcopy
import yaml
from .config import read_yaml, safe_name, load_config
from .artifacts import digest

def expand(root, preset, scenes=None, map_step=None):
    # preset: a name in config/wp4, or the Path of an experiments/EXX_*/config.yaml.
    root=Path(root); p=read_yaml(preset if isinstance(preset,Path) else root/'config/wp4'/f'{safe_name(preset)}.yaml')
    base=read_yaml(root/'config/experiments'/f'{safe_name(p.get('base','baseline'))}.yaml')
    rows=[]
    for scene in scenes or p['scenes']:
        for variant in p['variants']:
            e=deepcopy(base); e['scene']=safe_name(scene)
            if map_step is not None: e['split']['map_step']=map_step
            for key,value in variant['set'].items():
                parts=key.split('.'); target=e
                for part in parts[:-1]: target=target[part]
                if parts[-1] not in target: raise ValueError(f'Unknown parameter {key}')
                target[parts[-1]]=value
            rows.append((f'{scene}:{variant["label"]}',e))
    if len({label for label,_ in rows})!=len(rows): raise ValueError('Duplicate labels')
    return rows

def materialize(root,e):
    """Explicitly write a content-addressed experiment YAML; never overwrite baseline."""
    root=Path(root); name='wp4_'+digest(e); path=root/'config/experiments'/f'{name}.yaml'
    if path.exists():
        if read_yaml(path)!=e: raise ValueError('Experiment collision')
    else: path.write_text(yaml.safe_dump(e,sort_keys=False))
    return load_config(root,name)

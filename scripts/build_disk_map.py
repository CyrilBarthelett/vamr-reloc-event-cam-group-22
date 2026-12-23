"""Step 2 of 6: build the 3D map from ordinary images and scale it to metres.

NEEDS
  the split folder from step 1. A GPU is recommended. The mapping toolbox hloc is
  downloaded on the first run; its Python packages must be installed.

GIVES
  a map folder in artifacts/<scene>/disk_map/. The folder of the result is printed at the end.
  The next steps need it.

EXAMPLE (from the project folder)
  python scripts/build_disk_map.py --split artifacts/01_peanuts_light/split/<fingerprint>

OPTIONS
  --split        split folder from step 1 (required)
  --experiment   settings file in config/experiments/, without .yaml (default: baseline)
  --scene        scene to use, named like its file in config/scenes/ (default: the scene in
                 the settings file). Use the same scene in all steps.

This file only reads the options. The work is done in src/reloc/mapping.py.
"""
from pathlib import Path
import argparse,sys
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/'src'))
from reloc.config import load_config
from reloc.mapping import build_disk_map
from reloc.dependencies import prepare_hloc
import os
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--experiment',default='baseline'); p.add_argument('--scene'); p.add_argument('--split',required=True); a=p.parse_args(); cfg=load_config(ROOT,a.experiment,a.scene); repo=prepare_hloc(cfg); sys.path.insert(0,str(repo)); os.environ["TORCH_HOME"]=str(Path(cfg["paths"]["checkpoint_root"])/"torch"); print(build_disk_map(cfg,a.split))

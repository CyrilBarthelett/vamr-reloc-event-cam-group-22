"""Step 1 of 6: choose the map images and the queries of a scene.

NEEDS
  the scene in the dataset folder (dataset_root in config/project.yaml) and its settings in
  config/scenes/. No GPU.

GIVES
  a "split" folder in artifacts/<scene>/split/. The folder of the result is printed at the end.
  The next steps need it.

EXAMPLE (from the project folder)
  python scripts/prepare_scene.py

OPTIONS
  --experiment   settings file in config/experiments/, without .yaml (default: baseline)
  --scene        scene to use, named like its file in config/scenes/ (default: the scene in
                 the settings file). Use the same scene in all steps.

This file only reads the options. The work is done in src/reloc/prepare.py and split.py.
"""
from pathlib import Path
import argparse, sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from reloc.config import load_config
from reloc.prepare import prepare_scene
if __name__ == '__main__':
    p=argparse.ArgumentParser(); p.add_argument('--experiment',default='baseline'); p.add_argument('--scene'); args=p.parse_args()
    print(prepare_scene(load_config(ROOT,args.experiment,args.scene)))

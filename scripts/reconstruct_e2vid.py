"""Step 4 of 6: turn the events of every query into an image (only needed for WP2).

NEEDS
  the split folder from step 1 and the E2VID weights in checkpoints/. Uses the GPU. No map
  is needed.

GIVES
  a folder with one image per query in artifacts/<scene>/e2vid/. Its path is printed at the
  end; step 5 needs it for WP2.

EXAMPLE (from the project folder)
  python scripts/reconstruct_e2vid.py artifacts/01_peanuts_light/split/<fingerprint>

OPTIONS
  split_path     split folder from step 1 (required, written without an option name)
  --experiment   settings file in config/experiments/, without .yaml (default: baseline)
  --scene        scene to use, named like its file in config/scenes/ (default: the scene in
                 the settings file). Use the same scene in all steps.

This file only reads the options. The work is done in src/reloc/e2vid_stage.py and e2vid.py.
"""
from pathlib import Path
import sys,argparse
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/'src'))
from reloc.config import load_config
from reloc.e2vid_stage import reconstruct_e2vid
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('split_path'); p.add_argument('--experiment',default='baseline'); p.add_argument('--scene'); a=p.parse_args(); print(reconstruct_e2vid(load_config(ROOT,a.experiment,a.scene),a.split_path))

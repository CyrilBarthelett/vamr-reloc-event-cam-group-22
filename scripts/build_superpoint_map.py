"""Step 3 of 6: build the SuperPoint map, which all methods use for localization.

NEEDS
  the DISK map folder from step 2, and the EI-Nexus and SuperPoint weights in
  checkpoints/. Uses the GPU set by "device" in config/project.yaml.

GIVES
  a map folder in artifacts/<scene>/superpoint_map/. The folder of the result is printed at the end.
  The next steps need it.

EXAMPLE (from the project folder)
  python scripts/build_superpoint_map.py artifacts/01_peanuts_light/disk_map/<fingerprint>

OPTIONS
  disk_path      DISK map folder from step 2 (required, written without an option name)
  --experiment   settings file in config/experiments/, without .yaml (default: baseline)
  --scene        scene to use, named like its file in config/scenes/ (default: the scene in
                 the settings file). Use the same scene in all steps.

This file only reads the options. The work is done in src/reloc/sp_stage.py and superpoint_map.py.
"""
from pathlib import Path
import sys,argparse
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/'src'))
from reloc.config import load_config
from reloc.sp_stage import build_superpoint_map
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('disk_path'); p.add_argument('--experiment',default='baseline'); p.add_argument('--scene'); a=p.parse_args(); print(build_superpoint_map(load_config(ROOT,a.experiment,a.scene),a.disk_path))

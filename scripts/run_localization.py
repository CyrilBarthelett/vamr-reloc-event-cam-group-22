"""Step 5 of 6: estimate the camera poses of the queries with one method.

NEEDS
  the folders from steps 1, 2 and 3, for WP2 also the one from step 4, and the weights in
  checkpoints/. Uses the GPU.

GIVES
  without --full   a quick test with 5 queries, saved in smoke_artifacts/
  with --full      all queries, saved in artifacts/<scene>/. Use these for the report.

EXAMPLE (from the project folder)
  python scripts/run_localization.py --mode events --window A --split S --disk D --map M
  S, D and M are the folders from steps 1, 2 and 3.

OPTIONS
  --mode         frames (WP1), e2vid (WP2) or events (WP3) (required)
  --split, --disk, --map   folders from steps 1, 2 and 3 (required)
  --e2vid        folder from step 4 (required for WP2)
  --window       event window for WP3: A, B or C (default: A)
  --full         run all queries
  --experiment   settings file in config/experiments/, without .yaml (default: baseline)
  --scene        scene to use, named like its file in config/scenes/ (default: the scene in
                 the settings file). Use the same scene in all steps.

The 5 test queries are spread over the whole recording, as in the experiments in experiments/.

This file only reads the options. The work is done in src/reloc/localization_stage.py.
"""
import argparse,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/'src'))
from reloc.config import load_config
from reloc.localization_stage import run_localization
from reloc.wp4_runner import choose_smoke_queries
p=argparse.ArgumentParser(); p.add_argument('--experiment',default='baseline'); p.add_argument('--scene'); p.add_argument('--split',required=True); p.add_argument('--map',required=True); p.add_argument('--disk',required=True); p.add_argument('--e2vid'); p.add_argument('--mode',choices=['frames','e2vid','events'],required=True); p.add_argument('--window',choices=['A','B','C'],default='A'); p.add_argument('--full',action='store_true'); a=p.parse_args()
print(run_localization(load_config(ROOT,a.experiment,a.scene),a.split,a.map,a.disk,a.e2vid,mode=a.mode,window=a.window,smoke_ids=None if a.full else choose_smoke_queries(a.split)))

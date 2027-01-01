"""Extra step: how much of the position error comes from the map? (report, Sec. 4.6)

HOW IT WORKS
  The map images are not exactly where the ground truth says. For every query, the mean
  position error of the map images just before and after it (20 frames) is subtracted from the
  error of the query, as vectors. If the error becomes much smaller, it came from the map.
  Queries without a pose, or without a neighboring image in the map, are left out.

NEEDS
  finished full runs of E01, their maps in artifacts/, and the dataset (ground truth). No GPU.

GIVES
  experiments/summary/map_error_effect.csv    median error before and after, per scene and method

EXAMPLE (from the project folder)
  python scripts/analyze_map_error.py

OPTIONS
  --scenes    default: all five scenes of the report

The work is done in src/reloc/failures.py.
"""
import argparse,sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
root=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(root/'src'))
import pandas as pd
from reloc.failures import map_error_effect
SCENES=['00_peanuts_dark','01_peanuts_light','08_peanuts_running','02_rocket_earth_light','03_rocket_earth_dark']
if __name__=='__main__':
    p=argparse.ArgumentParser(description='Position error without the error of the map'); p.add_argument('--scenes',nargs='+',default=SCENES); a=p.parse_args()
    with ProcessPoolExecutor(3) as pool: t=pd.concat(pool.map(partial(map_error_effect,root),a.scenes),ignore_index=True)
    out=root/'experiments/summary/map_error_effect.csv'; out.parent.mkdir(exist_ok=True); t.to_csv(out,index=False)
    print(t.to_string(index=False)); print(out)

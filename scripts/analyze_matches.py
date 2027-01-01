"""Extra step: how many matches are there, and how many are correct? (report, Secs. 4.6 and 4.7)

HOW IT WORKS
  Every run saves the matches between a query and the 3D map points. For each query this
  counts them, and the share that agrees with the estimated pose (RANSAC inliers). It also
  gives the share of matches below the confidence limit, and how many of those are inliers.
  The table has the medians over the queries.
  "Correct" means: agrees with the ESTIMATED pose. When that pose is wrong, so are its inliers.

NEEDS
  finished full runs of E01 in artifacts/. No GPU and no dataset.

GIVES
  experiments/summary/match_statistics.csv    one row per scene and method

EXAMPLE (from the project folder)
  python scripts/analyze_matches.py

OPTIONS
  --scenes    default: all five scenes of the report
  --limit     confidence limit, default 0.1 as in E08

The work is done in src/reloc/failures.py.
"""
import argparse,sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
root=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(root/'src'))
import pandas as pd
from reloc.failures import match_statistics
SCENES=['00_peanuts_dark','01_peanuts_light','08_peanuts_running','02_rocket_earth_light','03_rocket_earth_dark']
if __name__=='__main__':
    p=argparse.ArgumentParser(description='Number of matches and share of inliers'); p.add_argument('--scenes',nargs='+',default=SCENES); p.add_argument('--limit',type=float,default=.1); a=p.parse_args()
    with ProcessPoolExecutor(3) as pool: t=pd.concat(pool.map(partial(match_statistics,root,limit=a.limit),a.scenes),ignore_index=True)
    out=root/'experiments/summary/match_statistics.csv'; out.parent.mkdir(exist_ok=True); t.to_csv(out,index=False)
    print(t.to_string(index=False)); print(out)

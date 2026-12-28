"""Extra step: find out why queries fail, with example images.

NEEDS
  a finished experiment (its runs_full.csv) and the dataset. No GPU.

GIVES
  experiments/<experiment>/results/<scene>/failures/
    conditions.csv          motion, map coverage, light and errors of every query
    conditions.png/.pdf     failures against turning speed and map coverage
    examples.png/.pdf       images of the queries on which most methods fail
    confidence_limit.csv    only with --confidence-test: WP3 without its uncertain matches

EXAMPLE (from the project folder)
  python scripts/analyze_failures.py --scene 01_peanuts_light

OPTIONS
  --scene             scene to look at
  --experiment        folder in experiments/ (default: E01_baseline_generalization)
                      E08_wp3_confidence shows WP3 without its uncertain matches, next to
                      WP1 and WP2 from E01. Its examples are queries that still fail, and up
                      to two that the filter fixed ("was" is WP3-A of E01)
  --confidence-test   also compute the WP3 poses again (minutes to an hour, only CPU)
  --limits            confidence limits to test (default: 0 0.1 0.2; 0 = keep all matches)

This file only reads the options. The work is done in src/reloc/failures.py.
"""
import argparse,os,sys
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ.setdefault(k,'1')
from pathlib import Path
root=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(root/'src'))
from reloc.failures import analyze_failures,confidence_test
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--scene',required=True); p.add_argument('--experiment',default='E01_baseline_generalization'); p.add_argument('--confidence-test',action='store_true'); p.add_argument('--limits',type=float,nargs='+',default=[0.,.1,.2]); a=p.parse_args()
    print(analyze_failures(root,a.scene,a.experiment))
    if a.confidence_test: print(confidence_test(root,a.scene,a.experiment,tuple(a.limits)).to_string(index=False))

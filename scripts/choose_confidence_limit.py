"""Extra step: find the best confidence limit for WP3 (the 0.1 used in E08).

HOW IT WORKS
  The poses of WP3 are computed again from the saved matches of E01, each time without the
  matches below a limit, and with three RANSAC seeds. The queries localized within
  25 cm / 5 degrees are added up over the scenes and averaged over the seeds. With limit 0
  and seed 0 the poses must be the same as in E01; this is checked.

NEEDS
  finished full runs of E01 on these scenes. No GPU, but many CPU cores help. It takes
  minutes to an hour per scene.

GIVES
  experiments/summary/confidence_limit.csv                              totals per limit
  experiments/E01_.../results/<scene>/failures/confidence_limit.csv     counts per scene

EXAMPLES (from the project folder)
  python scripts/choose_confidence_limit.py
  python scripts/choose_confidence_limit.py --from-saved    only adds up the saved tables

OPTIONS
  --scenes       default: the three peanuts scenes. The rocket scenes are left out on purpose:
                 they test whether the chosen limit also helps on other scenes
  --limits       default: 0 0.05 0.1 0.2 0.3 0.5 (0 = keep all matches)
  --from-saved   do not compute the poses again

The work is done in src/reloc/failures.py.
"""
import argparse,os,sys
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ.setdefault(k,'1')
from pathlib import Path
root=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(root/'src'))
import pandas as pd
from reloc.failures import confidence_test,limit_totals
from reloc.summary import TUNED
E01='E01_baseline_generalization'
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--scenes',nargs='+',default=list(TUNED)); p.add_argument('--limits',type=float,nargs='+',default=[0.,.05,.1,.2,.3,.5]); p.add_argument('--from-saved',action='store_true'); a=p.parse_args()
    tables={}
    for s in a.scenes:
        saved=root/'experiments'/E01/'results'/s/'failures/confidence_limit.csv'
        if a.from_saved and not saved.is_file(): raise SystemExit(f'No saved table for {s}. Run without --from-saved.')
        if not a.from_saved: print('Computing',s,flush=True)
        tables[s]=pd.read_csv(saved) if a.from_saved else confidence_test(root,s,E01,tuple(a.limits))
    t=limit_totals(tables); out=root/'experiments/summary/confidence_limit.csv'; out.parent.mkdir(exist_ok=True); t.to_csv(out,index=False)
    total=t[t.method=='all']; print(total.to_string(index=False)); print('Most queries within 25 cm / 5 deg: limit',total.loc[total['25cm_5deg'].idxmax(),'limit']); print(out)

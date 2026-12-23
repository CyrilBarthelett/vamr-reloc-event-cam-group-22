"""E07: How many warm-up windows does E2VID need before the query window?

WHY
E2VID has a memory: each image also depends on the windows processed before it. We
feed it some earlier windows (the warm-up) before the query window. More warm-up may
give better images, but takes longer and reaches further into the past.

WHAT IS TESTED (values in config.yaml)
  0 / 2 / 5 / 10 (baseline) / 20 warm-up windows

WHAT STAYS THE SAME
107,520 events per window, query window centered on the query time, same E2VID weights,
image post-processing, map, matcher and RANSAC threshold (12 px).

HOW TO RUN (from the project folder)
  python experiments/E07_e2vid_warmup/run.py
      prints the plan only, runs nothing
  python experiments/E07_e2vid_warmup/run.py --smoke --split S --disk D --map M
      quick try with up to 5 queries per variant
  python experiments/E07_e2vid_warmup/run.py --full --split S --disk D --map M
      all queries; use these numbers in the report
S, D and M are the artifact folders of the split, the DISK map and the SuperPoint map.

NOTE
Every variant needs its own E2VID reconstruction of all queries, even with --smoke.

RESULTS (in results/<scene>/)
  runs_smoke.csv, runs_full.csv  where each variant saved its output, or its error
  metrics_full.csv               recall at 10 cm/3 deg, 25 cm/5 deg and 50 cm/10 deg,
                                 and median errors (full runs only)

HOW TO READ THEM
Look for the point where more warm-up stops helping. With 0 the image comes from the
query window only. Near the start of a recording there may be too few earlier events;
the code then uses as many warm-up windows as fit, so check the number really used.

The code that does the work is shared: src/reloc/experiment_cli.py.
"""
import sys
from pathlib import Path
experiment_folder = Path(__file__).resolve().parent
sys.path.insert(0, str(experiment_folder.parents[1] / 'src'))
from reloc.experiment_cli import main

if __name__ == '__main__':
    main(experiment_folder)

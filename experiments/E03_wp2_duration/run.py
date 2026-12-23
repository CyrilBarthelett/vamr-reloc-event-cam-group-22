"""E03: How long should a fixed-duration E2VID window be for WP2?

WHY
E02 fixes the number of events, so the time covered depends on the motion. Here the
time is fixed instead, and the number of events changes from query to query. Together
they show which way of cutting the event stream suits WP2 better.

WHAT IS TESTED (values in config.yaml)
  10 / 20 / 50 ms per window

WHAT STAYS THE SAME
Windows centered on the query time, 10 warm-up windows, same E2VID weights, image
post-processing, map, matcher and RANSAC threshold (12 px).

HOW TO RUN (from the project folder)
  python experiments/E03_wp2_duration/run.py
      prints the plan only, runs nothing
  python experiments/E03_wp2_duration/run.py --smoke --split S --disk D --map M
      quick try with up to 5 queries per variant
  python experiments/E03_wp2_duration/run.py --full --split S --disk D --map M
      all queries; use these numbers in the report
S, D and M are the artifact folders of the split, the DISK map and the SuperPoint map.

NOTE
Every variant needs its own E2VID reconstruction of all queries, even with --smoke.

RESULTS (in results/<scene>/)
  runs_smoke.csv, runs_full.csv  where each variant saved its output, or its error
  metrics_full.csv               recall at 10 cm/3 deg, 25 cm/5 deg and 50 cm/10 deg,
                                 and median errors (full runs only)

HOW TO READ THEM
Compare with E02. Slow motion produces few events, so also look at the event count per
query and at queries without a pose. The warm-up windows have the same duration as the
query window, so the total history grows with the duration too.

The code that does the work is shared: src/reloc/experiment_cli.py.
"""
import sys
from pathlib import Path
experiment_folder = Path(__file__).resolve().parent
sys.path.insert(0, str(experiment_folder.parents[1] / 'src'))
from reloc.experiment_cli import main

if __name__ == '__main__':
    main(experiment_folder)

"""E09: Does WP2 keep its lead when it uses the event windows of WP3?

WHY
In E01, WP2 always uses 107,520 events centered on the query time, while WP3 uses the
windows A, B and C. The two methods therefore see different events. Here WP2 gets the
windows of WP3, so that the methods can be compared window by window. Window C also shows
whether WP2 needs events from after the query time, which a live system does not have yet.

WHAT IS TESTED (values in config.yaml)
  WP2-A   33 ms, centered on the query time
  WP2-B   470,000 events, centered on the query time
  WP2-C   33 ms, ending at the query time

WHAT STAYS THE SAME
10 warm-up windows, same E2VID weights, image post-processing, map, matcher and RANSAC
threshold (12 px).

HOW TO RUN (from the project folder)
  python experiments/E09_wp2_windows/run.py
      prints the plan only, runs nothing
  python experiments/E09_wp2_windows/run.py --smoke --split S --disk D --map M
      quick try with up to 5 queries per variant
  python experiments/E09_wp2_windows/run.py --full --split S --disk D --map M
      all queries; use these numbers in the report
S, D and M are the artifact folders of the split, the DISK map and the SuperPoint map.

NOTE
Every variant needs its own E2VID reconstruction of all queries, even with --smoke.

RESULTS (in results/<scene>/)
  runs_smoke.csv, runs_full.csv  where each variant saved its output, or its error
  metrics_full.csv               recall at 10 cm/3 deg, 25 cm/5 deg and 50 cm/10 deg,
                                 and median errors (full runs only)

HOW TO READ THEM
Compare WP2-A, B and C with WP3-A, B and C in E01 (all matches) and E08 (matches above
0.1), and with WP2 in E01. Only the query window is the same for both methods: WP2 also
sees the 10 warm-up windows before it. They have the size of the query window, so the
total history is longest where that window covers the most time.

The code that does the work is shared: src/reloc/experiment_cli.py.
"""
import sys
from pathlib import Path
experiment_folder = Path(__file__).resolve().parent
sys.path.insert(0, str(experiment_folder.parents[1] / 'src'))
from reloc.experiment_cli import main

if __name__ == '__main__':
    main(experiment_folder)

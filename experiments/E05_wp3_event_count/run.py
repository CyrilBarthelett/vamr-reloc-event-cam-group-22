"""E05: How many events per window work best for WP3?

WHY
E04 fixes the time covered by a window. Here the number of events is fixed instead, so
every query gets the same amount of data. Together they show whether WP3 needs a stable
amount of events or a stable duration.

WHAT IS TESTED (values in config.yaml)
  100,000 / 250,000 / 470,000 (baseline, WP3-B) events per window

WHAT STAYS THE SAME
Windows centered on the query time, EI-Nexus weights, 1,024 features, matching against
all map images, same map and RANSAC threshold (12 px).

HOW TO RUN (from the project folder)
  python experiments/E05_wp3_event_count/run.py
      prints the plan only, runs nothing
  python experiments/E05_wp3_event_count/run.py --smoke --split S --disk D --map M
      quick try with up to 5 queries per variant
  python experiments/E05_wp3_event_count/run.py --full --split S --disk D --map M
      all queries; use these numbers in the report
S, D and M are the artifact folders of the split, the DISK map and the SuperPoint map.

NOTE
The variants are written into window slot A, so the 470,000 variant equals the baseline
WP3-B although its window is called A here. No E2VID reconstruction is needed.

RESULTS (in results/<scene>/)
  runs_smoke.csv, runs_full.csv  where each variant saved its output, or its error
  metrics_full.csv               recall at 10 cm/3 deg, 25 cm/5 deg and 50 cm/10 deg,
                                 and median errors (full runs only)

HOW TO READ THEM
Compare with E04. During slow motion a fixed count can cover a long time, so also check
the real window duration and the camera motion inside the window.

The code that does the work is shared: src/reloc/experiment_cli.py.
"""
import sys
from pathlib import Path
experiment_folder = Path(__file__).resolve().parent
sys.path.insert(0, str(experiment_folder.parents[1] / 'src'))
from reloc.experiment_cli import main

if __name__ == '__main__':
    main(experiment_folder)

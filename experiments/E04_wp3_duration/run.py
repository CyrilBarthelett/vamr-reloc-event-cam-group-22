"""E04: How long should a fixed-duration event window be for WP3?

WHY
WP3 matches events directly with the map images, without reconstructing an image.
Short windows may hold too few events. Long windows hold more, but the camera moves
while they are collected. We expect a middle value to work best; this is a hypothesis.

WHAT IS TESTED (values in config.yaml)
  10 / 20 / 33 (baseline, WP3-A) / 50 / 100 ms per window

WHAT STAYS THE SAME
Windows centered on the query time, EI-Nexus weights, 1,024 features, matching against
all map images, same map and RANSAC threshold (12 px).

HOW TO RUN (from the project folder)
  python experiments/E04_wp3_duration/run.py
      prints the plan only, runs nothing
  python experiments/E04_wp3_duration/run.py --smoke --split S --disk D --map M
      quick try with up to 5 queries per variant
  python experiments/E04_wp3_duration/run.py --full --split S --disk D --map M
      all queries; use these numbers in the report
S, D and M are the artifact folders of the split, the DISK map and the SuperPoint map.

NOTE
No E2VID reconstruction is needed.

RESULTS (in results/<scene>/)
  runs_smoke.csv, runs_full.csv  where each variant saved its output, or its error
  metrics_full.csv               recall at 10 cm/3 deg, 25 cm/5 deg and 50 cm/10 deg,
                                 and median errors (full runs only)

HOW TO READ THEM
Plot recall, position error and rotation error against the duration. The number of
inliers and events per query helps to explain why a duration works or fails.

The code that does the work is shared: src/reloc/experiment_cli.py.
"""
import sys
from pathlib import Path
experiment_folder = Path(__file__).resolve().parent
sys.path.insert(0, str(experiment_folder.parents[1] / 'src'))
from reloc.experiment_cli import main

if __name__ == '__main__':
    main(experiment_folder)

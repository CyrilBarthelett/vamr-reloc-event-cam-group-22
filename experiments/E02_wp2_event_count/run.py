"""E02: How many events per E2VID reconstruction window work best for WP2?

WHY
E2VID turns a group of events into an image. Too few events may give an incomplete
image. Too many cover a longer time, during which the camera moves.

WHAT IS TESTED (values in config.yaml)
  15,000 / 30,000 / 60,000 / 107,520 (baseline) / 200,000 events per window
  At 640 x 480 this is about 0.05 to 0.65 events per pixel.

WHAT STAYS THE SAME
Windows centered on the query time, 10 warm-up windows, same E2VID weights, image
post-processing, map, matcher and RANSAC threshold (12 px).

HOW TO RUN (from the project folder)
  python experiments/E02_wp2_event_count/run.py
      prints the plan only, runs nothing
  python experiments/E02_wp2_event_count/run.py --smoke --split S --disk D --map M
      quick try with up to 5 queries per variant
  python experiments/E02_wp2_event_count/run.py --full --split S --disk D --map M
      all queries; use these numbers in the report
S, D and M are the artifact folders of the split, the DISK map and the SuperPoint map.

NOTE
Every variant needs its own E2VID reconstruction of all queries, even with --smoke.

RESULTS (in results/<scene>/)
  runs_smoke.csv, runs_full.csv  where each variant saved its output, or its error
  metrics_full.csv               recall at 10 cm/3 deg, 25 cm/5 deg and 50 cm/10 deg,
                                 and median errors (full runs only)

HOW TO READ THEM
Plot recall and median errors against the event count. Warm-up windows have the same
size as the query window, so more events per window also means a longer history: 11
windows give 165,000 events in total at 15,000, but 2,200,000 at 200,000. The effects
of window size and history are therefore mixed. E07 studies the history on its own.

The code that does the work is shared: src/reloc/experiment_cli.py.
"""
import sys
from pathlib import Path
experiment_folder = Path(__file__).resolve().parent
sys.path.insert(0, str(experiment_folder.parents[1] / 'src'))
from reloc.experiment_cli import main

if __name__ == '__main__':
    main(experiment_folder)

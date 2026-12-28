"""E10: What does the reconstruction by E2VID add to a plain picture of the events?

WHY
WP2 and WP3 represent the events differently (image or voxel grid), but their features and
matcher differ too, so comparing them does not isolate the representation. Here only the way
the events become a picture changes. SuperPoint, LightGlue, the map and the pose step are
those of WP2.

WHAT IS TESTED (values in config.yaml)
  E2VID-no-warmup   image reconstructed by E2VID from the query window only
  event-picture     brighter events minus darker events in every pixel, same query window
WP2 of E01 is the third version: E2VID with 10 warm-up windows.

WHAT STAYS THE SAME
107,520 events centered on the query time, map, features, matcher and RANSAC threshold
(12 px).

HOW TO RUN (from the project folder)
  python experiments/E10_representation/run.py
      prints the plan only, runs nothing
  python experiments/E10_representation/run.py --smoke --split S --disk D --map M
      quick try with up to 5 queries per variant
  python experiments/E10_representation/run.py --full --split S --disk D --map M
      all queries; use these numbers in the report
S, D and M are the artifact folders of the split, the DISK map and the SuperPoint map.

RESULTS (in results/<scene>/)
  runs_smoke.csv, runs_full.csv  where each variant saved its output, or its error
  metrics_full.csv               recall at 10 cm/3 deg, 25 cm/5 deg and 50 cm/10 deg,
                                 and median errors (full runs only)
In results.csv, both variants are called "e2vid", because they use the code of WP2.

HOW TO READ THEM
event-picture against E2VID-no-warmup: the effect of the representation, same events.
E2VID-no-warmup against WP2 in E01: the effect of the memory of E2VID.
SuperPoint and LightGlue were trained on photos, which favors the photo-like image of E2VID.
A bad result of the event picture therefore does not mean that it holds less information.

The code that does the work is shared: src/reloc/experiment_cli.py.
"""
import sys
from pathlib import Path
experiment_folder = Path(__file__).resolve().parent
sys.path.insert(0, str(experiment_folder.parents[1] / 'src'))
from reloc.experiment_cli import main

if __name__ == '__main__':
    main(experiment_folder)

"""E01: Do the five baseline methods rank the same way on other scenes?

WHY
The baseline was measured on one scene only (01_peanuts_light). A ranking seen on one
scene can come from its lighting, motion or map quality. This experiment repeats the
same five methods on other scenes, first 00_peanuts_dark and 08_peanuts_running.

WHAT IS TESTED (values in config.yaml)
  WP1    ordinary camera images
  WP2    images reconstructed from events with E2VID
  WP3-A  events matched directly (EI-Nexus), 33 ms window centered on the query time
  WP3-B  same, 470,000 events centered on the query time
  WP3-C  same, 33 ms window ending at the query time
  WP3-10ms  same as WP3-A with a 10 ms window, the best duration of E04 on 01_peanuts_light

WHAT STAYS THE SAME
All settings of config/experiments/baseline.yaml. Only the scene changes.

HOW TO RUN (from the project folder)
  python experiments/E01_baseline_generalization/run.py
      prints the plan only, runs nothing
  python experiments/E01_baseline_generalization/run.py --smoke --split S --disk D --map M
      quick try with up to 5 queries per variant
  python experiments/E01_baseline_generalization/run.py --full --split S --disk D --map M
      all queries; use these numbers in the report
S, D and M are the artifact folders of the split, the DISK map and the SuperPoint map.

NOTE
A new scene first needs config/scenes/<scene>.yaml, its split and both maps (see
scripts/). Then choose it with --scene.

RESULTS (in results/<scene>/)
  runs_smoke.csv, runs_full.csv  where each variant saved its output, or its error
  metrics_full.csv               recall at 10 cm/3 deg, 25 cm/5 deg and 50 cm/10 deg,
                                 and median errors (full runs only)

HOW TO READ THEM
Compare the order of the methods between scenes, not only the recall values. Each scene
has its own map, so a drop shared by all methods can come from a weaker map. Check
the map statistics before blaming a method.

The code that does the work is shared: src/reloc/experiment_cli.py.
"""
import sys
from pathlib import Path
experiment_folder = Path(__file__).resolve().parent
sys.path.insert(0, str(experiment_folder.parents[1] / 'src'))
from reloc.experiment_cli import main

if __name__ == '__main__':
    main(experiment_folder)

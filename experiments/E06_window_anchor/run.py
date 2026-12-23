"""E06: WP3: window centered on the query time, or ending at it (no future events)?

WHY
A centered window also uses events from after the query time. A live system does not have
these yet and would have to wait. A window that ends at the query time uses only past
events. This experiment measures what that costs in accuracy.

WHAT IS TESTED (values in config.yaml)
  center  16.5 ms before and 16.5 ms after the query time (baseline WP3-A)
  end     the 33 ms before the query time (baseline WP3-C)

WHAT STAYS THE SAME
Window length of 33 ms, EI-Nexus weights, 1,024 features, matching against all map
images, same map and RANSAC threshold (12 px).

HOW TO RUN (from the project folder)
  python experiments/E06_window_anchor/run.py
      prints the plan only, runs nothing
  python experiments/E06_window_anchor/run.py --smoke --split S --disk D --map M
      quick try with up to 5 queries per variant
  python experiments/E06_window_anchor/run.py --full --split S --disk D --map M
      all queries; use these numbers in the report
S, D and M are the artifact folders of the split, the DISK map and the SuperPoint map.

NOTE
Both variants use the baseline settings of WP3-A and WP3-C. Other durations (10, 20,
50 ms) can be added in config.yaml. No E2VID reconstruction is needed.

RESULTS (in results/<scene>/)
  runs_smoke.csv, runs_full.csv  where each variant saved its output, or its error
  metrics_full.csv               recall at 10 cm/3 deg, 25 cm/5 deg and 50 cm/10 deg,
                                 and median errors (full runs only)

HOW TO READ THEM
The pose is always evaluated at the query time, but the middle of the "end" window lies
16.5 ms earlier. Fast motion can therefore add an error. Discuss accuracy together
with the delay, since only "end" works without future events.

The code that does the work is shared: src/reloc/experiment_cli.py.
"""
import sys
from pathlib import Path
experiment_folder = Path(__file__).resolve().parent
sys.path.insert(0, str(experiment_folder.parents[1] / 'src'))
from reloc.experiment_cli import main

if __name__ == '__main__':
    main(experiment_folder)

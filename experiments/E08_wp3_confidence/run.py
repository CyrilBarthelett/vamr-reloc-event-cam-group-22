"""E08: WP3: does dropping uncertain matches help?

WHY
Every match has a confidence between 0 and 1. LightGlue (WP1 and WP2) drops matches below
0.1. EI-Nexus (WP3) keeps all of them by default, and most of these uncertain matches are
wrong. This experiment gives WP3 the same limit.

WHAT IS TESTED (values in config.yaml)
  WP3-A, WP3-B, WP3-C, WP3-10ms   as in E01, but without the matches below 0.1

HOW THE LIMIT WAS CHOSEN
The poses of E01 were computed again from the saved matches with the limits 0, 0.05, 0.1,
0.2, 0.3 and 0.5, on 00_peanuts_dark, 01_peanuts_light and 08_peanuts_running, with three
RANSAC seeds. 0.1 localized the most queries (25 cm / 5 deg), nearly tied with 0.2.
  scripts/analyze_failures.py --confidence-test --limits 0 0.05 0.1 0.2 0.3 0.5
Tables: experiments/E01_baseline_generalization/results/<scene>/failures/confidence_limit.csv
02_rocket_earth_light and 03_rocket_earth_dark were not used for this choice. They test
whether the limit also helps on other scenes.

WHAT STAYS THE SAME
Everything else, so compare each variant with the one of the same name in E01 (for
WP3-10ms on 01_peanuts_light: variant 10 of E04).

HOW TO RUN (from the project folder)
  python experiments/E08_wp3_confidence/run.py
      prints the plan only, runs nothing
  python experiments/E08_wp3_confidence/run.py --smoke --split S --disk D --map M
      quick try with up to 5 queries per variant
  python experiments/E08_wp3_confidence/run.py --full --split S --disk D --map M
      all queries; use these numbers in the report
S, D and M are the artifact folders of the split, the DISK map and the SuperPoint map.

RESULTS (in results/<scene>/)
  runs_smoke.csv, runs_full.csv  where each variant saved its output, or its error
  metrics_full.csv               recall at 10 cm/3 deg, 25 cm/5 deg and 50 cm/10 deg,
                                 and median errors (full runs only)

HOW TO READ THEM
Another RANSAC seed changes the counts by a few queries, so ignore smaller differences.

The code that does the work is shared: src/reloc/experiment_cli.py.
"""
import sys
from pathlib import Path
experiment_folder = Path(__file__).resolve().parent
sys.path.insert(0, str(experiment_folder.parents[1] / 'src'))
from reloc.experiment_cli import main

if __name__ == '__main__':
    main(experiment_folder)

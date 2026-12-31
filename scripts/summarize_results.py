"""Extra step: put the results of all experiments into tables and figures.

NEEDS
  finished experiments (their runs_full.csv) and their runs in artifacts/. No GPU. It reads every
  runs_full.csv, so all runs named there must be on this computer: see run_pipeline.py --report.
  For the robustness figure, scenes.csv and fast_turns.csv, first run scripts/analyze_failures.py on every scene of E01.

GIVES
  experiments/summary/
    all_results.md, all_results.csv   every run: recall, median errors, computing time
    scenes.csv                        motion, light and map quality of every scene
    fast_turns.csv                    localized queries up to and above 200 degrees/s (all scenes)
    recall_by_scene                   all methods on all scenes (E01), WP3 also with filter (E08)
    error_curves                      share of queries below every error (E01, E08)
    settings                          effect of the settings tested in E02 to E07
    filter_effect (also .csv)         what the filter fixes and breaks (E08 against E01), apart for the
                                      scenes used to choose its limit and the others
    robustness (also .csv)            recall against motion, map coverage and brightness (E01, E08)
    computing_time                    time per query (E01, E08)
  "+ filter" is WP3 without its matches below a confidence of 0.1.
  Figures are saved as PNG and PDF.

EXAMPLE (from the project folder)
  python scripts/summarize_results.py

The work is done in src/reloc/summary.py.
"""
import argparse,sys
from pathlib import Path
root=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(root/'src'))
from reloc.summary import summarize
if __name__=='__main__':
    argparse.ArgumentParser(description='Tables and figures of all experiments. No options.').parse_args(); print(summarize(root))

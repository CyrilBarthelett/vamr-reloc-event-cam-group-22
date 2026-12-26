"""Extra step: put the results of all experiments into tables and figures.

NEEDS
  finished experiments E01 to E07 (their runs_full.csv) and their runs in artifacts/. No GPU.
  For the robustness figure first run scripts/analyze_failures.py on every scene of E01.

GIVES
  experiments/summary/
    all_results.md, all_results.csv   every run: recall, median errors, computing time
    recall_by_scene                   all methods on all scenes (E01)
    error_curves                      share of queries below every error (E01)
    settings                          effect of the settings tested in E02 to E07
    robustness (also .csv)            recall against motion, map coverage and brightness (E01)
    computing_time                    time per query (E01)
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

"""Step 6 of 6: compare finished runs and make the tables and figures.

NEEDS
  full runs from step 5, listed in a file in config/comparisons/. No GPU.

GIVES
  a folder in artifacts/<scene>/analysis/ with recall and error tables, failed queries and
  figures (PNG and PDF). Its path is printed at the end.

EXAMPLE (from the project folder)
  python scripts/analyze_results.py --comparison baseline

OPTIONS
  --comparison   file in config/comparisons/, without .yaml (default: baseline)

This file only reads the options. The work is done in src/reloc/analysis.py and analysis_stage.py.
"""
import argparse,sys
from pathlib import Path
root=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(root/'src'))
from reloc.analysis_stage import analyze
p=argparse.ArgumentParser(); p.add_argument('--comparison',default='baseline'); a=p.parse_args(); print(analyze(root,a.comparison))

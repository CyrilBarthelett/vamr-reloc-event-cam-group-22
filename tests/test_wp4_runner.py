"""Tests for the experiment runner (wp4_config.py, wp4_runner.py).

CHECKS
  * by default only the plan is returned and nothing is computed
  * another scene or map_step can be chosen while the tested values stay the same
  * the maximum number of runs must be at least 1
  * the quick test uses up to 5 queries, spread from the first to the last one

WHY IT MATTERS
All folders in experiments/ use this code. A mistake could start long computations by
accident or test the wrong values.

RUN IT (from the project folder)
  PYTHONPATH=src python -m unittest discover -s tests -p test_wp4_runner.py
In PowerShell, first run: $env:PYTHONPATH = 'src'
It uses small made-up data: no dataset, GPU or saved results are needed.
"""
import tempfile, unittest
from pathlib import Path
from reloc.wp4_runner import plan,execute,choose_smoke_queries
from reloc.wp4_config import expand
ROOT=Path(__file__).resolve().parents[1]
class TestWP4(unittest.TestCase):
    def test_dry(self):
        rows=plan(ROOT,ROOT/'experiments/E04_wp3_duration/config.yaml'); self.assertEqual(len(rows),5); self.assertEqual(execute(ROOT,rows,{}),rows)
    def test_isolation(self):
        rows=expand(ROOT,ROOT/'experiments/E02_wp2_event_count/config.yaml',['00_peanuts_dark'],80); self.assertEqual(rows[0][1]['split']['map_step'],80); self.assertEqual(rows[0][1]['scene'],'00_peanuts_dark'); self.assertEqual(rows[0][1]['e2vid']['n_events'],15000)
    def test_smoke_queries(self):
        with tempfile.TemporaryDirectory() as folder:
            table=Path(folder)/'queries.csv'
            table.write_text('# metadata\nframe_id\n'+''.join(f'{i:010d}\n' for i in range(20,1020,40)))
            self.assertEqual(choose_smoke_queries(folder),[20,260,500,740,980])
            table.write_text('# metadata\nframe_id\n0000000007\n'); self.assertEqual(choose_smoke_queries(folder),[7])
            table.write_text('# metadata\nframe_id\n')
            with self.assertRaises(ValueError): choose_smoke_queries(folder)
    def test_budget(self):
        with self.assertRaises(ValueError): execute(ROOT,[],{},dry_run=False,run_full=True,max_new_runs=0)

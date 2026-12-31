"""Tests for the one-command pipeline (scripts/run_pipeline.py) and the choice of the WP3 limit.

CHECKS
  * --report covers all scenes, and E02 to E07 only on 01_peanuts_light
  * every experiment number belongs to exactly one folder, unknown ones are refused
  * a failing step stops the pipeline; otherwise its last printed line is returned
  * limits are summed over the scenes and averaged over the seeds
  * scenes tested with different limits or seeds are not added up

RUN IT (from the project folder)
  PYTHONPATH=src python -m unittest discover -s tests -p test_run_pipeline.py
In PowerShell, first run: $env:PYTHONPATH = 'src'
It uses small made-up data: no dataset, GPU or saved results are needed.
"""
import contextlib, importlib.util, io, tempfile, unittest
from pathlib import Path
import pandas as pd
from reloc.failures import limit_totals
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('run_pipeline',ROOT/'scripts/run_pipeline.py'); rp=importlib.util.module_from_spec(spec); spec.loader.exec_module(rp)

class Pipeline(unittest.TestCase):
    def test_plan(self):
        plan=dict(rp.make_plan([],[],report=True)); self.assertEqual(len(plan),5)
        self.assertEqual(plan['01_peanuts_light'],[f'E{i:02d}' for i in range(1,11)])
        self.assertTrue(all(v==['E01','E08','E09','E10'] for k,v in plan.items() if k!='01_peanuts_light'))
        self.assertEqual(rp.make_plan(['a'],['E08','E01']),[('a',['E01','E08'])])
    def test_experiments(self):
        for e in rp.EVERY_SCENE+rp.ONE_SCENE: self.assertTrue(rp.experiment_folder(e).startswith(e))
        with self.assertRaises(SystemExit): rp.experiment_folder('E99')
    def test_call(self):
        with tempfile.TemporaryDirectory() as d,contextlib.redirect_stdout(io.StringIO()):
            f=Path(d)/'step.py'; f.write_text('print("first"); print("last\\n")'); self.assertEqual(rp.call(f),'last')
            f.write_text('raise SystemExit(3)')
            with self.assertRaises(SystemExit): rp.call(f)

class Limits(unittest.TestCase):
    def table(self,*counts): return pd.DataFrame([dict(method=m,limit=l,seed=s,**{'25cm_5deg':n}) for m,l,s,n in counts])
    def test_totals(self):
        a=self.table(('A',0.,0,1),('A',0.,1,3),('B',0.,0,10),('B',0.,1,10)); b=self.table(('A',0.,0,5),('A',0.,1,5))
        t=limit_totals({'a':a,'b':b}).set_index('method')['25cm_5deg']
        self.assertEqual((t['all'],t['A'],t['B']),(17,7,10))
    def test_different_limits(self):
        with self.assertRaises(ValueError): limit_totals({'a':self.table(('A',0.,0,1)),'b':self.table(('A',.1,0,1))})

if __name__=='__main__': unittest.main()

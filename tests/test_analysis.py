"""Tests for the final metrics and comparisons (analysis.py).

CHECKS
  * a query without a pose counts as a miss in the recall
  * runs on different maps are refused in "strict" mode and allowed in "robustness" mode
  * runs from different scenes are never compared query by query

WHY IT MATTERS
These functions produce the numbers in the report. Leaving out failed queries would make a
method look better than it is.

RUN IT (from the project folder)
  PYTHONPATH=src python -m unittest discover -s tests -p test_analysis.py
In PowerShell, first run: $env:PYTHONPATH = 'src'
It uses small made-up data: no dataset, GPU or saved results are needed.
"""
import unittest, copy
import pandas as pd
from reloc.analysis import metrics, compatibility, paired
class AnalysisTests(unittest.TestCase):
    def fixture(self):
        s=dict(scene='s',calibration_sha256='c',inputs=dict(queries='q',rotation_correction='r'),dependencies=dict(superpoint_map='m',split='s'),parameters=dict(evaluation=dict(recall_thresholds=[[.1,3]])))
        d=pd.DataFrame(dict(query_name=['a','b'],t_ref_s=[1.,2.],success=[True,False],err_t_m=[.01,float('nan')],err_r_deg=[2.,float('nan')],err_r_deg_corr=[1.,float('nan')]))
        return dict(spec=s,data=d)
    def test_failure(self):
        m=metrics({'a':self.fixture()}); self.assertEqual(m.recall.tolist(),[.5,.5])
    def test_modes(self):
        a=self.fixture(); b=copy.deepcopy(a); b['spec']['dependencies']['superpoint_map']='other'
        with self.assertRaises(ValueError): compatibility(dict(a=a,b=b),'strict')
        compatibility(dict(a=a,b=b),'robustness'); self.assertEqual(paired(dict(a=a,b=b)).shared.iloc[0],2)
    def test_cross_scene(self):
        a=self.fixture(); b=copy.deepcopy(a); b['spec']['scene']='other'; self.assertTrue(paired(dict(a=a,b=b)).empty)

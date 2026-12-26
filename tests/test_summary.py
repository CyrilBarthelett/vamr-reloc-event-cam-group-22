"""Checks the counting in the summary table with made-up errors."""
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from reloc.summary import row

class SummaryTest(unittest.TestCase):
    def test_counts(self):
        d=pd.DataFrame(dict(success=[True,True,True,True,False],err_t_m=[.05,.20,.05,.40,np.nan],err_r_deg_corr=[1.,1.,8.,8.,np.nan]))
        r=row('E01','s','WP1',dict(data=d,diag=pd.DataFrame(dict(total_s=[1.,2.,3.])),path=Path('x')))
        self.assertEqual([r['10 cm / 3°'],r['25 cm / 5°'],r['50 cm / 10°']],[1,2,4])   # both limits must hold
        self.assertEqual((r['queries'],r['poses'],r['recall 25 cm / 5°']),(5,4,40.0))    # a failed query counts as a miss

if __name__=='__main__': unittest.main()

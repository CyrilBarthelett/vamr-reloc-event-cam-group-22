"""Checks the map error and match counts of the failure analysis with made-up values."""
import unittest
import numpy as np
from reloc.failures import match_shares,subtract_map_error

class FailuresTest(unittest.TestCase):
    def test_map_error(self):
        offsets={0:np.array([2.,0,0]),40:np.array([4.,0,0]),80:np.array([0,3.,0])}
        errors={20:np.array([3.,0,1.]),100:np.array([0,3.,4.]),200:np.array([9.,0,0])}
        d=subtract_map_error(errors,offsets,20)
        self.assertEqual(len(d),2)                          # frame 200 has no neighbor in the map
        np.testing.assert_allclose(d[0],[10**.5,1.])        # mean of two neighbors: (3,0,0)
        np.testing.assert_allclose(d[1],[5.,4.])            # only one neighbor
    def test_match_shares(self):
        n,inliers,low,low_inliers=match_shares([1,1,0,0],[.9,.05,.1,.01],.1)
        self.assertEqual((n,inliers,low,low_inliers),(4,.5,.5,.5))      # a confidence of exactly 0.1 is kept
        self.assertTrue(np.isnan(match_shares([1],[.9],.1)[3]))         # nothing below the limit

if __name__=='__main__': unittest.main()

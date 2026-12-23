"""Tests for placing the map onto the ground truth (mapping.py, evaluate.py).

CHECKS
  * a known scale, rotation and shift is recovered exactly
  * points that do not define a unique solution are refused
  * position and rotation errors have the right size and unit
  * a known constant rotation offset of the ground truth is recovered

WHY IT MATTERS
The alignment gives the map its real size. An error here would affect every position error
in the report.

RUN IT (from the project folder)
  PYTHONPATH=src python -m unittest discover -s tests -p test_map_alignment.py
In PowerShell, first run: $env:PYTHONPATH = 'src'
It uses small made-up data: no dataset, GPU or saved results are needed.
"""
import unittest
import numpy as np
from scipy.spatial.transform import Rotation as Rot
from reloc.mapping import umeyama,pose_errors
from reloc.evaluate import estimate_rotation_correction
class MappingTests(unittest.TestCase):
    def test_similarity(self):
        x=np.random.default_rng(42).normal(size=(20,3)); R=Rot.from_euler('xyz',[20,30,40],degrees=True).as_matrix(); t=np.array([1,2,3]); y=2.5*x@R.T+t
        a,b,c=umeyama(x,y); self.assertAlmostEqual(a,2.5); np.testing.assert_allclose(b,R,atol=1e-12); np.testing.assert_allclose(c,t,atol=1e-12)
    def test_degenerate(self):
        with self.assertRaises(ValueError): umeyama(np.zeros((4,3)),np.zeros((4,3)))
    def test_pose_errors(self):
        r=Rot.from_euler('x',10,degrees=True).as_matrix()[None]; a,b=pose_errors(np.ones((1,3)),r,np.zeros((1,3)),np.eye(3)[None]); np.testing.assert_allclose(a,np.sqrt(3)); np.testing.assert_allclose(b,10)
    def test_correction(self):
        g=Rot.random(10,random_state=42).as_matrix(); r=Rot.from_euler('z',2,degrees=True).as_matrix(); info=estimate_rotation_correction(g,g@r); np.testing.assert_allclose(info['R_corr'],r,atol=1e-12)

"""Tests for the calculations behind the pose of a query (superpoint_localize.py).

CHECKS
  * the same match found through several map images is merged into one
  * every feature and every 3D point counts only once as an inlier
  * 3D points are projected correctly, and points behind the camera are never accepted
  * the choice of event window changes WP3 results only, not WP1

WHY IT MATTERS
These steps are shared by all methods. Counting matches twice would make a pose look more
reliable than it is. Matching networks are not run here.

RUN IT (from the project folder)
  PYTHONPATH=src python -m unittest discover -s tests -p test_localization.py
In PowerShell, first run: $env:PYTHONPATH = 'src'
It uses small made-up data: no dataset, GPU or saved results are needed.
"""
import unittest
import numpy as np
from reloc.superpoint_localize import fuse, unique_inliers, project_errors
from reloc.artifacts import identity, digest
from reloc.config import load_config
from pathlib import Path
import copy
class Phase6(unittest.TestCase):
    def test_fusion(self):
        k,s,c,m,n=fuse([(0,4,.2,'a'),(0,4,.8,'a'),(0,4,.4,'b'),(0,5,.9,'a'),(1,-1,.9,'a')]); self.assertEqual(k.tolist(),[[0,4],[0,5]]); self.assertEqual(s.tolist(),[2,1]); np.testing.assert_allclose(m,[.6,.9]); self.assertEqual(fuse([])[0].shape,(0,2))
    def test_unique(self):
        k=np.array([[0,1],[0,2],[1,1],[2,3]]); self.assertEqual(unique_inliers(k,[1,2,3,20],12).tolist(),[True,False,False,False])
    def test_projection(self):
        np.testing.assert_equal(project_errors(np.array([[1,2],[0,0]]),np.array([[1,2,1],[0,0,-1]]),np.eye(3),np.zeros(3),np.eye(3)),[0,np.inf])
    def test_window_identity(self):
        c=load_config(Path(__file__).resolve().parents[1]); d=copy.deepcopy(c); d['experiment']['einexus']['window']='B'
        def spec(cfg,stage): return digest(identity(cfg,stage,inputs={'q':1},implementation={'a':1},runtime={'a':1},dependencies={'split':'a'*64,'superpoint_map':'b'*64}))
        self.assertEqual(spec(c,'frames_sp'),spec(d,'frames_sp')); self.assertNotEqual(spec(c,'einexus'),spec(d,'einexus'))

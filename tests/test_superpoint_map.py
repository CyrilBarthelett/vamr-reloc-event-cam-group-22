"""Tests for the preparation of the SuperPoint map (sp_stage.py).

CHECKS
  * a weights file is accepted only if its fingerprint is right
  * the folder of the external code contains its exact version
  * another DISK map gives another SuperPoint map, but a localization setting does not

WHY IT MATTERS
Wrong weights or another code version would change the results without an error message.
The map itself is not built here, since that needs a GPU and the dataset.

RUN IT (from the project folder)
  PYTHONPATH=src python -m unittest discover -s tests -p test_superpoint_map.py
In PowerShell, first run: $env:PYTHONPATH = 'src'
It uses small made-up data: no dataset, GPU or saved results are needed.
"""
import unittest,tempfile,hashlib
from pathlib import Path
from reloc.sp_stage import checkpoint,repo_path
from reloc.artifacts import identity,digest
from reloc.config import load_config
ROOT=Path(__file__).resolve().parents[1]
class Phase4(unittest.TestCase):
    def test_checkpoint(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'x'; p.write_bytes(b'abc'); c={'paths':{'root':d},'project':{'models':{'x':{'path':'x','sha256':hashlib.sha256(b'abc').hexdigest()}}}}
            self.assertEqual(checkpoint(c,'x'),p); p.write_bytes(b'bad'); self.assertRaises(ValueError,checkpoint,c,'x')
    def test_repo_path(self):
        c=load_config(ROOT); self.assertIn(c['project']['software']['einexus_commit'],str(repo_path(c,'einexus')))
    def test_dependency(self):
        c=load_config(ROOT)
        def spec(t): return digest(identity(c,'superpoint_map',inputs={'a':1},implementation={'a':1},runtime={'a':1},dependencies={'disk_map':t*64}))
        a=spec('a'); self.assertNotEqual(a,spec('b')); c['experiment']['localization']['seed']=12; self.assertEqual(a,spec('a'))

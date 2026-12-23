"""Tests for the settings (config.py) and the saved outputs (artifacts.py).

CHECKS
  * the baseline has the expected values, and incomplete settings are refused
  * the same settings always give the same fingerprint
  * a changed setting affects only the steps that use it: RANSAC does not change the map,
    the E2VID window does not change WP3, a new split changes everything built on it
  * a scene given to load_config replaces the scene of the experiment file
  * two scenes never share a cache folder or a fingerprint
  * unfinished, incomplete or modified artifacts are not accepted, and none is overwritten

WHY IT MATTERS
If this breaks, the pipeline could reuse an old result for new settings without anyone
noticing.

RUN IT (from the project folder)
  PYTHONPATH=src python -m unittest discover -s tests -p test_config_and_artifacts.py
In PowerShell, first run: $env:PYTHONPATH = 'src'
It uses small made-up data: no dataset, GPU or saved results are needed.
"""
import unittest, tempfile, copy, pathlib, shutil
from reloc.config import load_config, ConfigError
from reloc.artifacts import identity,digest,ArtifactStore,DEPS
ROOT=pathlib.Path(__file__).resolve().parents[1]
class Phase1(unittest.TestCase):
    def setUp(self): self.c=load_config(ROOT)
    def spec(self,stage,c=None): return identity(c or self.c,stage,inputs={'data':'synthetic'},implementation={'code':'synthetic'},runtime={'version':'synthetic'},dependencies={k:'a'*64 for k in DEPS[stage]})
    def test_baseline(self):
        self.assertEqual(self.c['experiment']['e2vid']['n_events'],107520); self.assertEqual(self.c['experiment']['split']['map_step'],40)
    def test_deterministic(self): self.assertEqual(digest(self.spec('split')),digest(self.spec('split')))
    def test_ransac(self):
        c=copy.deepcopy(self.c); c['experiment']['localization']['ransac_max_error_px']['event']=8
        self.assertEqual(self.spec('superpoint_map'),self.spec('superpoint_map',c)); self.assertNotEqual(self.spec('einexus'),self.spec('einexus',c))
    def test_window(self):
        c=copy.deepcopy(self.c); c['experiment']['e2vid']['n_events']=100000
        self.assertNotEqual(self.spec('e2vid'),self.spec('e2vid',c)); self.assertEqual(self.spec('einexus'),self.spec('einexus',c))
    def test_split(self):
        c=copy.deepcopy(self.c); c['experiment']['split']['map_step']=80
        self.assertNotEqual(self.spec('split'),self.spec('split',c))
        a=self.spec('disk_map'); b=copy.deepcopy(a); b['dependencies']['split']=digest(self.spec('split',c)); self.assertNotEqual(digest(a),digest(b))
    def test_scene(self):
        c=copy.deepcopy(self.c); c['scene']['scene']='other'; self.assertNotEqual(self.spec('split'),self.spec('split',c))
    def test_scene_option(self):
        dark=load_config(ROOT,scene='00_peanuts_dark')
        self.assertEqual(dark['scene']['scene'],'00_peanuts_dark'); self.assertEqual(dark['experiment']['scene'],'00_peanuts_dark')
        self.assertNotEqual(self.spec('split'),self.spec('split',dark))
        for wrong in ('not_a_scene','../01_peanuts_light',''):
            with self.assertRaises(ConfigError): load_config(ROOT,scene=wrong)
    def test_cache_and_validation(self):
        with tempfile.TemporaryDirectory() as t:
            p=pathlib.Path(t); shutil.copytree(ROOT/'config',p/'config'); shutil.copytree(ROOT/'calibration',p/'calibration')
            import yaml
            f=p/'config/experiments/baseline.yaml'; e=yaml.safe_load(f.read_text()); e['scene']='other'; f.write_text(yaml.safe_dump(e)); s=copy.deepcopy(self.c['scene']); s['scene']='other'; (p/'config/scenes/other.yaml').write_text(yaml.safe_dump(s)); c=load_config(p)
            self.assertNotEqual(c['paths']['cache_root'],self.c['paths']['cache_root']); del e['split']; f.write_text(yaml.safe_dump(e))
            with self.assertRaises(ConfigError): load_config(p)
    def test_artifact(self):
        with tempfile.TemporaryDirectory() as t:
            store=ArtifactStore(t); spec=self.spec('split'); tmp=store.begin(spec); (tmp/'queries.csv').write_text('test')
            self.assertIsNone(store.verify(spec,['queries.csv'])); path=store.complete(spec,tmp,['queries.csv'],resolved_config=self.c)
            self.assertIsNotNone(store.verify(spec,['queries.csv'])); self.assertIsNone(store.verify(spec,['missing']))
            (path/'queries.csv').write_text('corrupt'); self.assertIsNone(store.verify(spec,['queries.csv']))
            with self.assertRaises(FileExistsError): store.begin(spec)
    def test_dependency_required(self):
        with self.assertRaises(ValueError): identity(self.c,'disk_map',inputs={'a':1},implementation={'a':1},runtime={'a':1})
    def test_mode_independence(self):
        c=copy.deepcopy(self.c); c['experiment']['localization']['query_mode']='frames'; self.assertEqual(self.spec('einexus'),self.spec('einexus',c))
if __name__=='__main__': unittest.main()

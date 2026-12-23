"""Tests for the download of external code (dependencies.py).

CHECKS
  * the code is stored outside this project, in a folder named after its exact version
  * a copy with local changes or the wrong version is refused
  * a module loaded from another folder is noticed
  * the code is downloaded once and then reused

WHY IT MATTERS
Everyone in the team must run the same external code to get comparable results. Nothing is
downloaded in these tests. One of them needs Git to be installed.

RUN IT (from the project folder)
  PYTHONPATH=src python -m unittest discover -s tests -p test_dependencies.py
In PowerShell, first run: $env:PYTHONPATH = 'src'
It uses small made-up data: no dataset, GPU or saved results are needed.
"""
import tempfile, unittest, subprocess, copy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from reloc.config import load_config
from reloc.dependencies import hloc_path, prepare_hloc, git_revision, verify_import
ROOT=Path(__file__).resolve().parents[1]
class Dependencies(unittest.TestCase):
    def test_path(self):
        c=load_config(ROOT); p=hloc_path(c)
        self.assertTrue(p.is_relative_to((Path(c['paths']['root'])/c['project']['local_cache_root']).resolve()))
        self.assertFalse(p.is_relative_to(ROOT)); self.assertTrue(p.name.endswith(c['project']['software']['hloc_commit']))
    def test_local_git(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t); subprocess.run(['git','init','-q',t],check=True)
            (p/'source.py').write_text('original')
            subprocess.run(['git','-C',t,'add','.'],check=True)
            subprocess.run(['git','-C',t,'-c','user.name=Test','-c','user.email=test@example.invalid','commit','-qm','fixture'],check=True)
            self.assertEqual(len(git_revision(p)[0]),40)
            (p/'source.py').write_text('changed')
            with self.assertRaises(ValueError): git_revision(p)
    def test_import(self):
        verify_import('/tmp/local',SimpleNamespace(__file__='/tmp/local/hloc/__init__.py'))
        with self.assertRaises(ValueError): verify_import('/tmp/local',SimpleNamespace(__file__='/tmp/old/hloc/__init__.py'))
    def test_clone_and_reuse(self):
        with tempfile.TemporaryDirectory() as t:
            c=load_config(ROOT); c['paths']['external_root']=t; p=hloc_path(c); commit=c['project']['software']['hloc_commit']
            with patch('reloc.dependencies.subprocess.run') as run, patch('reloc.dependencies.git_revision',return_value=(commit,'')):
                self.assertEqual(prepare_hloc(c),p); self.assertEqual(run.call_count,3)
                self.assertIn(commit,run.call_args_list[1].args[0]); p.mkdir(); run.reset_mock(); prepare_hloc(c); run.assert_not_called()
            with patch('reloc.dependencies.git_revision',return_value=('0'*40,'')):
                with self.assertRaises(ValueError): prepare_hloc(c)

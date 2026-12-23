"""Download external research code in one exact version and check it.

WHY
Our methods use code from other research groups. Their repositories change over time, so
config/project.yaml names one exact version (commit) for each. Everyone in the team then
runs the same code.

FUNCTIONS
  git_revision    returns the version of a copy; refuses a copy with local changes
  hloc_path       folder where hloc (the mapping toolbox) belongs
  prepare_hloc    downloads hloc if needed and checks its version
  verify_import   checks that Python loaded the module from our copy, not from another
                  installation on the computer

The other repositories (EI-Nexus, LightGlue, E2VID) are downloaded in sp_stage.py and
e2vid_stage.py with the same checks. All copies are stored outside this project, in the
cache folder set by local_cache_root in config/project.yaml.

IF IT FAILS
"files modified" or "revision mismatch" means that the downloaded copy was changed. Use a
fresh copy instead of editing it.
"""
from pathlib import Path
import re
import subprocess
import sys

HLOC_URL = 'https://github.com/cvg/Hierarchical-Localization/'

def git_revision(repo):
    def git(*args):
        return subprocess.check_output(['git','-C',str(repo),*args],text=True).strip()
    if git('status','--porcelain','--untracked-files=no'):
        raise ValueError('Tracked hloc files modified; use a fresh local checkout')
    subs = git('submodule','status','--recursive')
    if any(line.startswith(('-', '+','U')) for line in subs.splitlines()):
        raise ValueError('hloc submodule mismatch')
    return git('rev-parse','HEAD'), subs

def hloc_path(cfg):
    commit = cfg['project']['software']['hloc_commit']
    if not isinstance(commit,str) or not re.fullmatch('[0-9a-f]{40}',commit):
        raise ValueError('hloc requires a full pinned commit')
    return Path(cfg['paths']['external_root']) / ('Hierarchical-Localization-' + commit)

def prepare_hloc(cfg):
    repo = hloc_path(cfg)
    commit = cfg['project']['software']['hloc_commit']
    repo.parent.mkdir(parents=True,exist_ok=True)
    if not repo.exists():
        subprocess.run(['git','clone','--no-checkout',HLOC_URL,str(repo)],check=True)
        subprocess.run(['git','-C',str(repo),'checkout','--detach',commit],check=True)
        subprocess.run(['git','-C',str(repo),'submodule','update','--init','--recursive'],check=True)
    actual, subs = git_revision(repo)
    if actual != commit:
        raise ValueError('hloc revision mismatch; use a fresh local checkout')
    return repo

def verify_import(repo, module):
    if not Path(module.__file__).resolve().is_relative_to(Path(repo).resolve()):
        raise ValueError('Wrong hloc import; restart runtime and initialize local checkout')

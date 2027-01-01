"""Run the whole pipeline with one command: maps, experiments, tables and figures.

NEEDS
  the weights and scenes (scripts/download_data.py) and a GPU. Run it in Linux or WSL2.

GIVES
  the same results as running the steps by hand:
    artifacts/<scene>/                       split, maps, images and poses
    experiments/<experiment>/results/<scene>/   tables, and pictures of failed queries
    experiments/summary/                     tables and figures of all experiments (--report)

EXAMPLES (from the project folder)
  python scripts/run_pipeline.py                         prints the plan, runs nothing
  python scripts/run_pipeline.py --smoke                 quick test with 5 queries per method
  python scripts/run_pipeline.py --full                  all methods on 01_peanuts_light
  python scripts/run_pipeline.py --scenes 00_peanuts_dark 08_peanuts_running --full
  python scripts/run_pipeline.py --report --full         every result of the report

OPTIONS
  --scenes       scenes to run (default: 01_peanuts_light)
  --experiments  experiments to run on these scenes, by number (default: E01, which compares
                 WP1, WP2 and WP3)
  --report       all scenes and experiments of the report. E02 to E07 use only 01_peanuts_light
  --keep-maps    use the split and maps of the finished E01 runs instead of building them.
                 Use it to compare with the report: a map that is built again is slightly
                 different, even with the same images. WP3 still varies by a few queries
  --smoke        5 queries per variant. The maps, and the images for WP2, are still made in full
  --full         all queries, then the failure analysis

If it stops, run the same command again: finished steps are found and not computed again.
Existing result tables of the same scene are replaced.

This file only calls the other scripts, one after the other.
"""
import argparse, os, subprocess, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/'src'))
FIRST='01_peanuts_light'                                          # E02 to E07 use only this scene
SCENES=(FIRST,'00_peanuts_dark','08_peanuts_running','02_rocket_earth_light','03_rocket_earth_dark')
EVERY_SCENE=('E01','E08','E09','E10'); ONE_SCENE=('E02','E03','E04','E05','E06','E07')

def experiment_folder(number):
    found=sorted((ROOT/'experiments').glob(f'{number}_*/run.py'))
    if len(found)!=1: raise SystemExit(f'Unknown experiment: {number}')
    return found[0].parent.name

def make_plan(scenes,experiments,report=False):
    """[(scene, [experiment numbers])]"""
    if report: return [(s,sorted(EVERY_SCENE+ONE_SCENE) if s==FIRST else list(EVERY_SCENE)) for s in SCENES]
    return [(s,sorted(set(experiments))) for s in scenes]

def missing_files(scene):
    """Files the scene needs that are not there yet."""
    from reloc.config import load_config
    cfg=load_config(ROOT,'baseline',scene)
    needed=[*cfg['paths']['files'].values(),*(ROOT/m['path'] for m in cfg['project']['models'].values())]
    return [str(p) for p in needed if not Path(p).exists()]

def finished_maps(scene):
    """Split, DISK map and SuperPoint map used by the finished runs of E01 on this scene."""
    import json
    from reloc.failures import by_token,read_runs,upstream
    try:
        run=next(iter(read_runs(ROOT,scene,experiment_folder('E01')).values())); split,smap=upstream(ROOT,run)
        disk=by_token(ROOT/'artifacts'/scene/'disk_map',json.loads((smap/'manifest.json').read_text())['identity']['dependencies']['disk_map'])
    except FileNotFoundError as e: raise SystemExit(f'--keep-maps: the maps of {scene} are not on this computer ({e}). Leave the option out to build them.')
    return str(split),str(disk),str(smap)

def call(*command):
    """Run one script, show its output, and return the last line it printed."""
    print('\n>>',' '.join(map(str,command)),flush=True); last=''
    env={**os.environ,'PYTHONUNBUFFERED':'1'}
    with subprocess.Popen([sys.executable,*map(str,command)],cwd=ROOT,env=env,stdout=subprocess.PIPE,text=True,encoding='utf-8',errors='replace') as p:
        for line in p.stdout:
            print(line,end='',flush=True)
            if line.strip(): last=line.strip()
    if p.returncode: raise SystemExit(f'\nStopped: {command[0]} failed. After fixing the problem, run the same command again.')
    return last

def folder(*command):
    """Run a step that prints the folder of its result last."""
    path=call(*command)
    if not Path(path).is_dir(): raise SystemExit(f'\nStopped: {command[0]} did not print a result folder.')
    return path

def main():
    p=argparse.ArgumentParser(description='Run the whole pipeline with one command.')
    p.add_argument('--scenes',nargs='+',default=[FIRST]); p.add_argument('--experiments',nargs='+',default=['E01'])
    p.add_argument('--report',action='store_true',help='all scenes and experiments of the report')
    p.add_argument('--keep-maps',action='store_true',help='use the maps of the finished E01 runs')
    size=p.add_mutually_exclusive_group(); size.add_argument('--smoke',action='store_true',help='5 queries per variant'); size.add_argument('--full',action='store_true',help='all queries')
    a=p.parse_args(); plan=make_plan(a.scenes,a.experiments,a.report); names={e:experiment_folder(e) for _,es in plan for e in es}
    for scene,es in plan: print(f'{scene}:','maps of the finished E01 runs,' if a.keep_maps else 'split, DISK map, SuperPoint map,','then',', '.join(es))
    if not (a.smoke or a.full): print('Plan only, nothing was run. Add --smoke or --full to run it.'); return
    missing=[f for scene,_ in plan for f in missing_files(scene)]
    if missing: raise SystemExit('Missing files, see scripts/download_data.py:\n'+'\n'.join(sorted(set(missing))))
    kept={scene:finished_maps(scene) for scene,_ in plan} if a.keep_maps else {}    # stops early if a map is missing
    for scene,es in plan:
        if kept: split,disk,smap=kept[scene]
        else:
            split=folder('scripts/prepare_scene.py','--scene',scene)
            disk=folder('scripts/build_disk_map.py','--scene',scene,'--split',split)
            smap=folder('scripts/build_superpoint_map.py','--scene',scene,disk)
        for e in es: call(f'experiments/{names[e]}/run.py','--scene',scene,'--split',split,'--disk',disk,'--map',smap,'--full' if a.full else '--smoke')
        if a.full:
            # The failure analysis of E08 compares with E01, so it needs both.
            if 'E01' in es: call('scripts/analyze_failures.py','--scene',scene)
            if {'E01','E08'}<=set(es): call('scripts/analyze_failures.py','--scene',scene,'--experiment',names['E08'])
    if a.report and a.full:
        call('scripts/choose_confidence_limit.py'); call('scripts/analyze_map_error.py'); call('scripts/analyze_matches.py'); call('scripts/summarize_results.py')
    print('\nDone. Tables and figures are in experiments/<experiment>/results/<scene>/'+(' and experiments/summary/' if a.report and a.full else ''))

if __name__=='__main__': main()

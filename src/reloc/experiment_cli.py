"""Shared command line of all experiments (experiments/EXX_*/run.py).

WHY THIS FILE EXISTS
All experiments follow the same steps and differ only in the values they test. The steps
are written once here, so each run.py only explains its experiment and calls `main`.

WHAT `main` DOES
  1. Reads the experiment's config.yaml. Each variant is the baseline experiment with a
     few settings changed (see wp4_config.py).
  2. Prints the plan. Without --smoke or --full it stops here, so nothing runs by accident.
  3. Runs every variant through wp4_runner.py: E2VID reconstruction if the variant needs
     it, then localization. If a variant fails, its error is saved and the others still run.
  4. Saves small tables in the experiment's results/<scene>/ folder.

OPTIONS
  --scene   scene to use instead of the one in config.yaml
  --split, --disk, --map   artifact folders of the split, the DISK map and the SuperPoint
            map of that scene. They must exist already: this file never builds maps.
  --smoke   up to 5 queries per variant, to check that everything works
  --full    all queries, for the real results

OUTPUTS
  runs_smoke.csv / runs_full.csv   artifact folder or error of every variant
  metrics_full.csv                 recall and median errors of the successful full runs,
                                   with raw and corrected rotation
Running again replaces these tables for the same scene. The large outputs (poses, matches,
images) go to artifacts/ and smoke_artifacts/, which are not in Git. Finished runs with
the same settings, inputs and code are reused instead of computed again.
"""
import argparse
from pathlib import Path
import pandas as pd
from .wp4_runner import plan, execute


def main(experiment_folder):
    experiment_folder = Path(experiment_folder).resolve()
    project_root = experiment_folder.parents[1]
    parser = argparse.ArgumentParser(description=f'Run {experiment_folder.name}')
    parser.add_argument('--scene', help='default: the scene in config.yaml')
    parser.add_argument('--split', help='split artifact folder of this scene')
    parser.add_argument('--disk', help='DISK map artifact folder')
    parser.add_argument('--map', help='SuperPoint map artifact folder')
    run_size = parser.add_mutually_exclusive_group()
    run_size.add_argument('--smoke', action='store_true', help='run up to 5 queries per variant')
    run_size.add_argument('--full', action='store_true', help='run all queries')
    arguments = parser.parse_args()

    scenes = [arguments.scene] if arguments.scene else None
    rows = plan(project_root, experiment_folder / 'config.yaml', scenes)
    for row in rows:
        print(row['label'], row['mode'], row['window'] or '')
    if not (arguments.smoke or arguments.full):
        print('Plan only, nothing was run. Add --smoke or --full to run it.')
        return

    if not (arguments.split and arguments.disk and arguments.map):
        parser.error('--split, --disk and --map are required to run')
    scene_names = {row['experiment']['scene'] for row in rows}
    if len(scene_names) != 1:
        parser.error('maps belong to one scene: choose it with --scene')
    maps = dict(split=arguments.split, disk_map=arguments.disk, superpoint_map=arguments.map)
    # A failing variant is recorded and the others still run.
    outcomes = execute(project_root, rows, {scene_names.pop(): maps}, dry_run=False,
                       run_smoke=arguments.smoke, run_full=arguments.full,
                       max_new_runs=len(rows), stop_on_error=False)

    size = 'full' if arguments.full else 'smoke'
    # One subfolder per scene, so running a second scene keeps the first results.
    results_folder = experiment_folder / 'results' / rows[0]['experiment']['scene']
    results_folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(outcomes).to_csv(results_folder / f'runs_{size}.csv', index=False)
    completed = {outcome['label']: outcome['full'] for outcome in outcomes if 'full' in outcome}
    if completed:
        from .analysis import load_run, metrics
        metrics({label: load_run(path) for label, path in completed.items()}).to_csv(
            results_folder / 'metrics_full.csv', index=False)
    print('Results:', results_folder)
    failed = [f"{outcome['label']}: {outcome['error']}" for outcome in outcomes if 'error' in outcome]
    if failed:
        raise SystemExit('Failed variants:\n' + '\n'.join(failed))

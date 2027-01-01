# Relocalizing an Event Camera in a Map Built from Ordinary Images

Mini-project #9, Vision Algorithms for Mobile Robotics (ETH/UZH), fall 2026.

We build a 3D map of a scene from ordinary images. Then we estimate where the camera was at a
given moment (a "query"), in three ways that all use the same map and the same queries:

| Method | What is matched with the map |
|---|---|
| WP1 | ordinary images |
| WP2 | images reconstructed from events with E2VID |
| WP3 | events directly, with EI-Nexus |

WP4 tests how robust the methods are. Each experiment has its own folder in `experiments/`.

## 1. Install

The full pipeline needs Linux or Ubuntu in WSL2, Python 3.12 and an NVIDIA graphics card. Run
these commands from the project folder:

```bash
python3.12 -m venv ~/venvs/eds
source ~/venvs/eds/bin/activate
pip install -r requirements-gpu.txt
pip install --no-deps "lightglue @ git+https://github.com/cvg/LightGlue@5a650c444718caffc2669dc0094cde908f42dd73"
```

If `python3.12` is not found, install Python 3.12 first. Other versions are not tested.

`requirements-gpu.txt` explains why there are two install commands. For scene preparation,
analysis and the unit tests, `pip install -r requirements.txt` is enough.

On Windows, use Ubuntu for all pipeline steps. A project in `C:\dev` is found there under
`/mnt/c/dev`.

## 2. Download the weights and scenes

They are in a private Hugging Face repo. You need an invitation from us; then log in once:

```bash
python -c "from huggingface_hub import login; login()"

# The weights and one scene (1.8 GB), enough for run_pipeline.py --smoke and --full
python scripts/download_data.py --scenes 01_peanuts_light

# All five scenes (14 GB), needed for run_pipeline.py --report --full
python scripts/download_data.py --scenes 00_peanuts_dark 01_peanuts_light 02_rocket_earth_light 03_rocket_earth_dark 08_peanuts_running
```

The scenes are saved in `../datasets_eds`, next to the project folder. They come from the public
[EDS dataset](https://rpg.ifi.uzh.ch/eds.html). `scripts/download_data.py` lists the available
scenes and their sizes.

## 3. Run the pipeline

### With one command

```bash
python scripts/run_pipeline.py                  # print the plan, run nothing
python scripts/run_pipeline.py --smoke          # quick test: 5 queries per method
python scripts/run_pipeline.py --full           # WP1, WP2 and WP3 on 01_peanuts_light
python scripts/run_pipeline.py --report --full  # every experiment of the report
```

It builds the maps, runs the experiments and makes the tables. If it stops, run the same command
again: finished steps are not computed again. Use `--scenes` to choose other scenes. With
`--keep-maps`, it uses the maps of the finished E01 runs in `artifacts/` instead of building them.

`--report --full` needs all five scenes (14 GB). On our laptop (RTX 3050, 6 GB) localizing the
queries takes about 15 hours; building the maps and choosing the confidence limit come on top.

### Step by step

Every step prints the folder of its result. Copy that path into the next steps, in place of
`SPLIT`, `DISK`, `MAP` and `E2VID`.

```bash
SCENE=01_peanuts_light

# Step 1: choose the map images and the queries -> SPLIT
python scripts/prepare_scene.py --scene $SCENE

# Step 2: build the first 3D map and scale it to metres -> DISK
python scripts/build_disk_map.py --scene $SCENE --split SPLIT

# Step 3: build the map used by all methods -> MAP
python scripts/build_superpoint_map.py --scene $SCENE DISK

# Step 4: turn events into images, only for WP2 -> E2VID
python scripts/reconstruct_e2vid.py --scene $SCENE SPLIT

# Step 5: estimate the camera poses with one method
python scripts/run_localization.py --scene $SCENE --mode frames --split SPLIT --disk DISK --map MAP
python scripts/run_localization.py --scene $SCENE --mode e2vid  --split SPLIT --disk DISK --map MAP --e2vid E2VID
python scripts/run_localization.py --scene $SCENE --mode events --window A --split SPLIT --disk DISK --map MAP

# Step 6: make the tables and figures
python scripts/analyze_results.py --comparison baseline

# Extra: why do queries fail? Needs a finished experiment E01 on this scene
python scripts/analyze_failures.py --scene $SCENE

# Extra: tables and figures of all experiments, saved in experiments/summary/
# (needs the runs of all experiments on this computer: run_pipeline.py --report --full)
# (for the robustness figure, first run analyze_failures.py on every scene of E01)
# To see what the filter of E08 changes, add --experiment E08_wp3_confidence to analyze_failures.py
python scripts/summarize_results.py
```

- **Choosing the scene:** `--scene` takes the name of a file in `config/scenes/`. Without it, the
  scene in `config/experiments/baseline.yaml` is used. Use the same scene in all steps.
- **Quick test first:** step 5 runs only 5 queries. Add `--full` to run all of them. WP3 has three
  event windows: A, B and C.
- **Step 6:** first write the folders of the full runs in `config/comparisons/baseline.yaml`. That
  file also sets the scene.

Finished steps are reused if settings, inputs, code and library versions are the same. Do not edit
files in `artifacts/`: they are checked before they are used again.

## 4. Run an experiment

An experiment needs the split and both maps of its scene (steps 1 to 3). Without `--smoke` or
`--full` it only prints its plan:

```bash
python experiments/E01_baseline_generalization/run.py --scene $SCENE
python experiments/E01_baseline_generalization/run.py --scene $SCENE --split SPLIT --disk DISK --map MAP --smoke
```

| Experiment | Question |
|---|---|
| E01 | Do the methods rank the same way on other scenes? |
| E02 | WP2: how many events per window? |
| E03 | WP2: how long should a window of fixed duration be? |
| E04 | WP3: how long should a window of fixed duration be? |
| E05 | WP3: how many events per window? |
| E06 | WP3: window centered on the query time, or ending at it? |
| E07 | WP2: how many warm-up windows does E2VID need? |
| E08 | WP3: does it help to drop matches with a confidence below 0.1? |
| E09 | WP2: does it keep its lead over WP3 with the event windows of WP3? |
| E10 | WP2: what does E2VID add to a plain picture of the events? |

The tables are saved in the `results/` folder of the experiment.

## 5. Reproduce the results of the report

The report is [report/report.pdf](report/report.pdf). `python scripts/run_pipeline.py --report --full`
makes everything in this table except the files in `report/figures/`. The files are already in this repo, so you can also check the numbers without running anything. The last column
is the command for one result. Replace `RUN` by
`--scene SCENE --split SPLIT --disk DISK --map MAP --full` (see step 3), and repeat it for every
scene named. "Summary" is `python scripts/summarize_results.py`, which has to run last.

| Report | Result | File | Command |
|---|---|---|---|
| Table 1 | scenes and maps | `experiments/summary/scenes.csv` | E01 on all scenes, `analyze_failures.py`, summary |
| Table 2 | WP1, WP2 and WP3 | `experiments/summary/all_results.csv` | `python experiments/E01_baseline_generalization/run.py RUN` on all scenes, summary |
| Table 2, 10 ms on `01_peanuts_light` | the run with 10 ms in E04 | same file | `python experiments/E04_wp3_duration/run.py RUN` |
| Table 2, last row, and Table 4 | WP3 with the confidence limit | `experiments/summary/filter_effect.csv` and `all_results.csv` | `python experiments/E08_wp3_confidence/run.py RUN` on all scenes, summary |
| Table 3 | WP2 with the windows of WP3 | `experiments/summary/all_results.csv` | `python experiments/E09_wp2_windows/run.py RUN` on all scenes, summary |
| Table 3 | no warm-up, event picture | same file | `python experiments/E10_representation/run.py RUN` on all scenes, summary |
| Table 3, last column | turns above 200 °/s | `experiments/summary/fast_turns.csv` | `analyze_failures.py`, summary |
| Fig. 2 | maps from above | `report/figures/maps.pdf` | `python report/figures/make_figures.py . maps` |
| Fig. 3 | window length | `experiments/summary/settings.png` | `run.py RUN` of E02, E03, E04 and E05 on `01_peanuts_light`, summary |
| Sec. 4.3 | E2VID warm-up | same file | `python experiments/E07_e2vid_warmup/run.py RUN` on `01_peanuts_light`, summary |
| Fig. 4 | camera frame, E2VID image, event picture | `report/figures/representation.pdf` | `python report/figures/make_figures.py . representation` |
| Fig. 5 | motion, viewpoint and light | `experiments/summary/robustness.png` | `python scripts/analyze_failures.py --scene SCENE` on all scenes, summary |
| Fig. 6 | failure cases | `report/figures/failures.pdf` | `python report/figures/make_figures.py . failures` |
| Sec. 4.6 | failed queries, with images | `experiments/E01_baseline_generalization/results/<scene>/failures/` | `python scripts/analyze_failures.py --scene SCENE` |
| Sec. 4.6 | error without the map error | `experiments/summary/map_error_effect.csv` | `python scripts/analyze_map_error.py` |
| Secs. 4.6 and 4.7 | number of matches, share of correct ones | `experiments/summary/match_statistics.csv` | `python scripts/analyze_matches.py` |
| Sec. 4.7 | choice of the limit 0.1 | `experiments/summary/confidence_limit.csv` | `python scripts/choose_confidence_limit.py` |
| Sec. 4.2 | computing time | `experiments/summary/computing_time.png` | E01 on all scenes, summary |

`python report/figures/make_figures.py` makes Figs. 2 to 6 as they look in the report (about 5 minutes).
It needs the dataset, and the finished runs and maps in `artifacts/`.

**The numbers will not be exactly the same if you build the maps again.** COLMAP gives a slightly
different map every time, even with the same images. For `00_peanuts_dark`, the median error of the
map images was 1.3 cm in the report and 2.0 cm when we built it again. This changes the errors of
all methods. With the maps of the report in `artifacts/`, use `--keep-maps`. When we repeated E01 on
this scene that way, WP1 and WP2 found the same number of queries, with the same median errors. WP3
changed by up to 2 of 22 queries (25 cm / 5°), because its matches differ slightly in every run.

## 6. Run the unit tests

They need no dataset and no graphics card:

```bash
PYTHONPATH=src python -m unittest discover -s tests
```

## Folders

| Folder | Content |
|---|---|
| `scripts/` | the pipeline steps |
| `src/reloc/` | the code shared by the steps and experiments |
| `experiments/` | one folder per experiment: `run.py`, `config.yaml`, `results/` |
| `report/` | the report (PDF), its figures and the script that makes them |
| `config/` | settings of the project, scenes, methods and comparisons |
| `calibration/` | camera calibration |
| `tests/` | unit tests |
| `docs/` | background: [architecture](docs/architecture.md), [configuration](docs/configuration.md), [reproducibility](docs/reproducibility.md) |

Not in Git: `checkpoints/` (weights), `artifacts/` and `smoke_artifacts/` (large results).

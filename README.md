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
python3 -m venv ~/venvs/eds
source ~/venvs/eds/bin/activate
pip install -r requirements-gpu.txt
pip install --no-deps "lightglue @ git+https://github.com/cvg/LightGlue@5a650c444718caffc2669dc0094cde908f42dd73"
```

`requirements-gpu.txt` explains why there are two install commands. For scene preparation,
analysis and the unit tests, `pip install -r requirements.txt` is enough.

On Windows, use Ubuntu for all pipeline steps. A project in `C:\dev` is found there under
`/mnt/c/dev`.

## 2. Download the weights and scenes

They are in a private Hugging Face repo. Ask the team for access and log in once:

```bash
python -c "from huggingface_hub import login; login()"
python scripts/download_data.py --scenes 01_peanuts_light
```

The scenes are saved in `../datasets_eds`, next to the project folder. They come from the public
[EDS dataset](https://rpg.ifi.uzh.ch/eds.html). `scripts/download_data.py` lists the available
scenes and their sizes.

## 3. Run the pipeline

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

## 5. Run the unit tests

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
| `config/` | settings of the project, scenes, methods and comparisons |
| `calibration/` | camera calibration |
| `tests/` | unit tests |
| `notebooks/` | the earlier Colab notebooks; not needed to run the pipeline |
| `docs/` | background: [architecture](docs/architecture.md), [configuration](docs/configuration.md), [execution](docs/execution.md), [reproducibility](docs/reproducibility.md), [WP4](docs/wp4_experiments.md). Some parts still describe the Colab notebooks. |

Not in Git: `checkpoints/` (weights), `artifacts/` and `smoke_artifacts/` (large results).

"""Shared code of the event-camera relocalization project.

The question: how well can we find the position of an EVENT camera inside a 3D map that was
built from ORDINARY images? Three methods are compared on the same map and queries:
  WP1  ordinary images             (reference method)
  WP2  events -> E2VID image       (then handled like an ordinary image)
  WP3  events matched directly     (EI-Nexus network)
WP4 tests how robust they are when settings or scenes change (experiments/).

HOW THE FILES FIT TOGETHER (in the order they run)
  config.py, artifacts.py, dependencies.py    settings, saved outputs, external code
  data.py, events.py                          read the dataset, cut event windows
  prepare.py, split.py                        choose map images and queries
  mapping.py                                  3D map with DISK features, in real units
  sp_stage.py, superpoint_map.py              second map with SuperPoint features
  e2vid_stage.py, e2vid.py                    events -> images (WP2)
  localization_stage.py, superpoint_localize.py, einexus.py    estimate the query poses
  evaluate.py, analysis.py, analysis_stage.py errors, recall, comparisons, plots
  wp4_config.py, wp4_runner.py, experiment_cli.py    run the experiments
  dataset_inspection.py                       look at a new scene before using it

Files ending in _stage.py, and prepare.py and mapping.py, run one complete pipeline step
and save its output. The others hold the functions those steps use.

CHANGING CODE
Most outputs record a fingerprint of the files that made them. After any edit to those
files, even a comment, running that step again computes a new output instead of reusing
the old one. Existing outputs stay valid as input for later steps.
"""

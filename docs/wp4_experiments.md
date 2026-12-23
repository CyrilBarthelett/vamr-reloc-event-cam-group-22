# WP4 phases 4.1–4.2

Use notebook 08 to inspect a sequence and explicitly confirm its calibration and conventions before saving a scene YAML. The template is not proof of calibration compatibility. Inspection samples brightness and computes adjacent ground-truth pose speeds; these are preliminary sequence-level statistics.

Use notebook 09 to preview presets, select scenes and change MAP_STEP. To prepare a new scene, enable WRITE_CONFIGS and use the printed experiment name in notebooks 01 and 02; in notebook 03 change load_config(ROOT) to load_config(ROOT, experiment_name). Supply the resulting split and map paths in PATHS. Keep the same split for all window sweeps. Changing MAP_STEP changes the query set: this is not yet a controlled map-density experiment.

Dry run does not check artifact existence or predict exact runtime-dependent cache hits. Execution verifies dependencies and delegates reuse to the existing stages. MAX_NEW_RUNS conservatively caps attempted configurations (including cache hits); START selects the next slice. E2VID smoke requires a complete reconstruction. No automatic map construction. Existing baseline code and fingerprints are unchanged. Use a fresh GPU runtime for actual runs. For new scenes, verify E2VID sensor dimensions and time conventions against the experiment YAML; edit preset overrides as necessary. Timestamp-offset sweeps are not enabled because the existing localization timestamp check requires unshifted query times.

Use full output paths to create a comparison YAML for notebook 06. RANSAC replay, reference subsets, controlled map density, detailed motion and illumination analysis, and failure visualization are later WP4 phases. No new dataset or GPU execution has been validated offline.

# Architecture

The shared split feeds DISK SfM and E2VID independently. DISK SfM is metrically aligned to map-frame ground truth; SuperPoint triangulation inherits its fixed camera poses but constructs new points. All three localization modalities use the same SuperPoint map and geometric backend. E2VID images retain distortion until localization. EI-Nexus uses raw events. Analysis consumes completed localization artifacts. The original DISK query localization is not integrated.

Modules: config/artifacts manage identities; data/events/split/prepare handle scene inputs; mapping handles DISK SfM; superpoint_map and sp_stage handle SP mapping; e2vid and e2vid_stage handle reconstruction; superpoint_localize and localization_stage handle pose estimation; evaluate handles errors; analysis and analysis_stage handle comparisons.

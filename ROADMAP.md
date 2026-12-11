# FitVision roadmap

## Phase 1 · Pose foundation

CPU inference, video and webcam input, timestamped pose landmarks, skeleton rendering, runtime measurements, and tests.

## Phase 2 · Joint angles and temporal features

Implemented bilateral elbow, shoulder, hip, knee, and ankle angles, quality gating, timestamp-aware smoothing and velocity, CSV and JSON exports, preview overlays, and offline plots. Benchmarked the squat clip and compared six image-space angles against hand-marked points. See [WORKLOG.md](WORKLOG.md) for results and limitations.

## Phase 3 · Repetition counting and movement analytics

Implemented CLI-selected bicep curl, squat, and shoulder press profiles with a timestamp-based counter, per-repetition movement measurements, a preview overlay, and CSV and JSON reports. Evaluated on independently annotated public video excerpts. [Results and failure cases](WORKLOG.md)

## Phase 3.1 · Adaptive counting and paired evaluation

Added a rest-calibrated cycle detector, confidence-aware side handoffs, separate image-space range targets, and onset and return timing. Preserved fixed counting as the reproducible baseline. Added same-input benchmarks with distinct development, diagnostic, and newly annotated evaluation groups. [Comparison and limitations](WORKLOG.md)

## Phase 4 · Temporal exercise recognition

Implemented a subject-disjoint data path, logistic baseline, GRU, temporal CNN, and opt-in causal recognition with abstention and a repetition-aware router. Verified training and evaluation on 49 real MM-Fit excerpts. The held-out pilot covers three subjects and one reference camera, and manual selection with the fixed counter remains the default. [Dataset and measured evaluation](WORKLOG.md)

## Phase 5 · Interactive workout analytics

Added a local Streamlit dashboard for recorded uploads, annotated playback, interactive bilateral joint charts, session and repetition metrics, CSV/JSON reports, and CPU timing. Both counters and the experimental automatic mode use the existing pipeline. [App setup and screenshots](README.md#workout-analytics-app)

## Phase 6 · Portfolio release verification

Reproduced the evaluation inputs and results, verified the desktop CLI and local dashboard, and recorded a paired application benchmark. The portfolio materials document the observed failure cases and the scope of the pilot. [Release verification](WORKLOG.md#phase-6--portfolio-release-verification) · [Demo](docs/DEMO.md)

## Phase 7 · Custom gym equipment detection

Source-grouped data preparation, CVAT annotation policy, CPU YOLOX-Nano adapter, Kaggle transfer-learning recipe, and held-out evaluator are implemented. The next checkpoint requires sufficient rights-cleared, independently grouped dumbbell and barbell footage, reviewed labels and a GPU run. After validation-based threshold selection, score the exported detector on the untouched test set. [Feasibility and handoff](docs/EQUIPMENT.md)

## V2 · Movement and vision integration

Implemented opt-in tracking, wrist association, movement metrics, pretrained person segmentation, a five-branch fusion experiment and the extended Streamlit workflow. Verified local runtime behavior and controlled tracking comparisons. The next data milestone is a reviewed, venue-diverse two-class corpus with identity and wrist-state labels, paired exercise intervals, and reference person masks for a subset. Use an independent test only after selecting detector and tracker settings on validation. [V2 status and reproduction](docs/V2.md)

## Future work · External validation

Collect full-body clips across subjects, camera viewpoints, exercise variants, and occlusion conditions. Annotate exercise transitions and repetition boundaries with a second reviewer. Measure per-subject recognition and switching delay across sources, then evaluate how automatic routing affects repetition counts. Evaluate startup calibration and rapid return-to-rest behavior on development footage before expanding the adaptive counter.

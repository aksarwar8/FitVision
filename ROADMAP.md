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

Ran a real, source-group-disjoint YOLOX-Nano pilot and froze thresholds on validation. The small test exposed low precision and zero operating-point dumbbell recall. Expand venue and object-scale coverage, review both classes and negatives, and seal an independent replacement test before the larger GPU run. [Pilot results and handoff](docs/REAL_VALIDATION.md)

## V2 · Movement and vision integration

Implemented opt-in tracking, wrist association, movement metrics, pretrained person segmentation, a five-branch fusion experiment and the extended Streamlit workflow. Evaluated the pilot ONNX on real sparse identity labels, an external exercise cohort and independent sports person masks. The next data milestone is a reviewed, venue-diverse two-class corpus with continuous identities, wrist-state labels, paired exercise intervals, and reference gym person masks. [Measured limitations and reproduction](docs/REAL_VALIDATION.md)

## Future work · External validation

Collect full-body clips across subjects, camera viewpoints, exercise variants, and occlusion conditions. Annotate exercise transitions and repetition boundaries with a second reviewer. Measure per-subject recognition and switching delay across sources, then evaluate how automatic routing affects repetition counts. Evaluate startup calibration and rapid return-to-rest behavior on development footage before expanding the adaptive counter.

## Phase 8 · Movement coaching pilot

Implemented opt-in movement assessment, phase and exercise timelines, anonymous multi-person reports, an optional MoveNet backend, and estimated body-relative 3D. The measured next steps are independently reviewed viewpoint, form, phase, and multi-person footage, with camera variation, visible transitions and occlusion. Collect independent equipment groups before the staged GPU experiments. [Methods, evidence and open work](docs/PHASE8.md)

## Phase 9 · Accuracy and generalization

Benchmarked paired pose, recognition, decoding, viewpoint, equipment and anonymous tracking alternatives. The next evaluation milestone is a multi-production external cohort with complete exercise coverage, independently marked phase boundaries, calibrated or clearly labeled views, and dense identity references through occlusion. Equipment retraining awaits the reviewed CVAT expansion. [Results and promotion criteria](docs/PHASE9.md)

## Phase 10 · Dataset engineering and training

Added provenance and review contracts, experimental training and parity checks, an isolated Kaggle detector matrix, and source-held-out benchmarks. Next, expand the CVAT corpus across both equipment classes, establish new validation and sealed test sets, and collect complete independent exercise and phase labels. [Evidence and handoff](docs/PHASE10.md)

## Phase 11 · Local deployment and detector diagnostics

Added a bounded local API, optional API processing in Streamlit, containerized monitoring, a model registry, and CPU workload benchmarks. The Nano and Tiny warm-up results require repetition across seeds and a newly reviewed sealed corpus. Any multi-host deployment would require durable job storage and tenant-level authorization. [Phase 11 evidence](docs/PHASE11.md)

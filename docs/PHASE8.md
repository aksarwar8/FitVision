# Phase 8 · Experimental movement analysis and coaching

Phase 8 starts at `v2.0.0-rc1` on `phase8/intelligent-movement-analysis`. MediaPipe, manual exercise selection, fixed counting, and the existing V1 and V2 exports remain the defaults. Coaching, estimated 3D and anonymous multi-person analysis are independently selectable on the dashboard. The Phase 8 JSON report is added on demand.

## What the system measures

| Module | Design and limits |
| --- | --- |
| Form and feedback | Squat hip and curl/press elbow trajectories feed configurable range, symmetry, projected torso, elbow displacement and lateral sway observations. Findings record a time span, view, confidence, supporting values, thresholds and explanatory text. Sustained observations must pass quality and phase gates before emitting a cue. The engine applies global and repeat-code cooldowns. CLI audio is an optional Windows cue. Dashboard audio is a separate timeline of generated tones. |
| Viewpoint and scoring | Projected shoulder/hip breadth is divided by projected torso length. Ambiguous ratios, missing features and insufficient front facial support abstain. The estimate gates projected angle, laterality and torso observations. Repetition scoring exposes range, symmetry, temporal consistency, observation, and coverage components. Unavailable components are null. Inadequate coverage or unstable viewpoint gives insufficient evidence. The estimated view can be confidently wrong in an oblique recording. |
| Phases and exercise segments | A timestamp-based phase state machine uses velocity hysteresis, side continuity and dwell to distinguish eccentric, concentric, transition, pause, rest and unknown. Automatic exercise intervals use frozen V1 recognition windows plus time decay, label persistence, and independent stillness required for rest. A recording gap or low quality may produce unknown. Manual selection can still produce a rest interval. |
| Repetition consistency | Compare measured repetitions in the same exercise, view and side, retaining range, duration, observed directional tempo and pauses, angular speed and asymmetry. Repetition consistency uses dispersion over available measurements. Trends compare robust early/late summaries after at least six comparable repetitions. The outputs describe movement change. Physiological fatigue and clinical assessments require different reference data. |
| Pose backends | MediaPipe and optional CPU MoveNet share the `PoseEstimator` contract. MoveNet letterbox coordinates are mapped back into the original image and common landmarks map to their BlazePose indices. It does not supply BlazePose feet or world points. The documented MoveNet model is Apache-2.0. [Model card](https://storage.googleapis.com/movenet/MoveNet.SinglePose%20Model%20Card.pdf) |
| Anonymous multi-person | MediaPipe runs its person detector and pose head in multi-pose IMAGE mode. IoU/Kalman tracking attaches run-local IDs, updates gaps explicitly, and keeps independent causal features, counting and optional recognition. The dashboard selects a target report after analysis. A person who returns after termination starts a new track. |
| Estimated 3D | Optional MediaPipe world landmarks use a hip-centered basis aligned by shoulder direction and torso, with torso length as the scale. The report retains normalized 3D trajectories, step displacement and comparative projected angles. Depth and scale depend on monocular reconstruction. No calibration or external 3D reference was used. |

## Measured results

The checked-in [machine-readable summary](../evaluation/results/phase8_summary.json) records sample sizes, confusion matrices, hashes and backend timings. The [reviewed motion reference](../evaluation/results/phase8_reviewed_cohort.json) uses four separate source groups for phase and viewpoint labels. One reviewer marked approximate intervals from chronological real-video sheets before scoring outputs. Frame evaluation excludes 180 ms at each reference edge. This is a diagnostic with correlated frames, one reviewer, and no annotated phase-transition intervals for classification.

| Phase method | Guarded frames | Accuracy | Macro F1 | Matched internal changes / 18 | Timing MAE on matches |
| --- | ---: | ---: | ---: | ---: | ---: |
| Velocity threshold | 319 | 0.599 | 0.560 | 6 | 302 ms |
| Temporal state machine | 319 | 0.505 | 0.464 | 1 | 62 ms |

The state machine matched fewer boundaries. Its smaller timing error comes from a single match. Both methods missed the annotated rest frames, and most annotated pauses were classified as active movement or transition. Keep both as experimental baselines. A learned phase comparison remains open until source-disjoint training and validation groups cover all intended phase types, especially short transitions and occluded rests.

### Viewpoint, form and estimated 3D

The viewpoint heuristic was correct on 25/166 sampled frames, with 80 unknowns. Reference rows and output columns are both in front, side, oblique, unknown order.

| Reference | Front | Side | Oblique | Unknown |
| --- | ---: | ---: | ---: | ---: |
| Front | 0 | 0 | 11 | 58 |
| Side | 0 | 10 | 0 | 0 |
| Oblique | 0 | 50 | 15 | 22 |

Five of ten detected repetitions received an experimental score. The cropped curl, cropped press and historical oblique clip yielded insufficient-evidence scores. The studio squat illustrates the opposite failure mode. The heuristic often treated that oblique view as side, and scored four reps. None of these five benchmark clips emitted a coaching cue. Synthetic tests verify cue emission, gating and cooldown. Form or score accuracy requires independently reviewed deviations, including false-cue opportunities.

The five pose clips produced **876 estimated 3D frames out of 1,476**. Median projected-to-estimated angle differences by clip ranged from **5.6° to 26.7°**, rising on the cropped barbell curl. These are cross-representation differences. Coach-stage p50 on those clips ranged from **0.16 to 2.03 ms**, with estimated 3D enabled. No reference 3D angles or displacements were available.

### Automatic exercise segmentation

A continuous 61-second MM-Fit w13 excerpt contains supported squats, standing rest, preparation and unsupported pushups. Exercise boundaries use the authors' labels. The rest and preparation spans were conservatively marked from a two-second contact sheet. Other time is unscored. Only one test group and five reference spans are represented. [MM-Fit RGB release](https://zenodo.org/records/7672767)

| Variant | Segment precision | Recall | F1 at tIoU ≥ 0.50 | Matched tIoU | Boundary MAE for the match |
| --- | ---: | ---: | ---: | ---: | ---: |
| Raw accepted windows | 0.091 | 0.200 | 0.125 | 0.976 | 200 ms |
| Smoothed windows | 0.083 | 0.200 | 0.118 | 0.947 | 450 ms |
| Smoothing and persistent change detection | 0.063 | 0.200 | 0.095 | 0.917 | 700 ms |

Each variant recovered only the squat span at the matching threshold. Unsupported pushups were not reliably rejected. The matched boundary error uses one matched span and has no support for ordering the methods. The reference has deliberately unscored gaps, so it cannot establish exact timing for exercise-to-exercise boundaries. The comparison supplies evidence to retain manual selection.

### CPU pose benchmark

Five real recordings and 1,476 decoded frames per backend. Latency and FPS below are medians of the clip statistics. Full FPS covers decoding, inference, features and counting, with encoding excluded. Sampled peak process RSS is the maximum across runs in a shared process. A small set, one Windows laptop, and varying source resolution limit portability of the timing results.

| Backend | Pose p50 / p95 | Decode and analysis FPS | Common keypoint coverage | Common angle coverage | Count MAE on 3 annotated clips | Sampled peak RSS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MediaPipe Lite | 18.6 / 30.0 ms | 31.9 | 82.4% | 60.7% | 0.33 | 393 MiB |
| MoveNet Lightning | 7.4 / 14.2 ms | 68.0 | 61.3% | 39.2% | 1.00 | 369 MiB |

MediaPipe counted 1, 1 and 3 repetitions against references of 1, 2 and 3. MoveNet counted 0, 0 and 3. On the historical frame-level angle marks, MediaPipe matched 6/6 and had 6.13° mean absolute error. MoveNet passed the joint gate on 0/6, so its angle error is unavailable. Common-angle differences, quiet-period keypoint movement and cropped-arm coverage are provided per clip in the machine-readable report. Keypoint score thresholds are numerically shared but backend confidence scores are uncalibrated. Quiet-period motion proxies mix actual micro-movement and estimation jitter. MediaPipe remains the default.

### Anonymous tracking

A public-domain DVIDS clip provides 90 native frames, with six manually marked frames and 12 boxes from two anonymous tracks. Greedy, Kalman and two-pass achieved the same **0.500 MOTA, 0.556 IDF1, 0.451 HOTA**, zero switches and six misses. The partially occluded background person was missed, so zero switches give weak identity evidence. The end-to-end decode, pose and tracking analysis ran at **13.8 FPS** and sampled **207 MiB peak RSS**. Pose p50/p95 was **55.0/83.2 ms**, and track analysis p50/p95 was **1.64/10.39 ms**. On the separate 48-frame controlled crossing, greedy achieved **0.842 IDF1, 0.779 HOTA, one switch**, and the Kalman and two-pass modes each achieved **0.949 IDF1, 0.827 HOTA, zero switches**. The synthetic scores verify algorithm behavior independently of real pose detection. [DVIDS source and Public Domain notice](https://www.dvidshub.net/video/154426/fit-duty-upper-and-lower-body-strength) · [Manual anonymous boxes](../evaluation/results/phase8_person_reference.json)

## Equipment continuation

The 153 existing candidate frames from nine source groups are now packaged as one upload ZIP per CVAT group, with a review CSV and provenance. **Zero new images or boxes were accepted.** Assign each group to one dataset split before scoring. Manually add/move/remove boxes and verify equipment-free frames. Preserve a dedicated final test with independent scenes and small objects. Keep MM-Fit w13 out of equipment training if a future integrated benchmark uses the w13 motion sequence. Existing scored equipment test data was not used.

The Phase 7 weights were re-exported at three input sizes. The same 11 development images were used for validation and threshold calibration. These are inference-resolution measurements with frozen weights originally fitted at 320 px.

| Input | Validation mAP@50 | mAP@50:95 | Dumbbell AP@50 | Selected operating macro F1 | CPU detector p50 at AP score floor |
| --- | ---: | ---: | ---: | ---: | ---: |
| 320 | 0.425 | 0.137 | 0.499 | 0.307 | 32.5 ms |
| 416 | 0.404 | 0.076 | 0.451 | 0.382 | 38.1 ms |
| 512 | 0.208 | 0.035 | 0.332 | 0.283 | 49.5 ms |

Higher inference resolution alone did not improve ranked dumbbell AP. The 416 operating point traded additional false positives for stronger recall. The audit found 20 boxes per class in training. All 12 small dumbbell boxes came from one MM-Fit group, and 18 of 20 barbell boxes came from the same production. Before increasing class weights, review whether independent source and size bins contribute balanced positives. Hard-negative mining flagged all seven reviewed training negatives, all from one production, including **14 false-positive boxes**. Revisit these backgrounds and add new independent negatives. This is a training diagnostic. The Kaggle notebook separates resolution training from a mosaic ablation using the same seed and split. Transformed and repeated examples remain in their existing source group. No new GPU run was performed.

Official YOLOX-Tiny is an Apache-2.0 project alternative. PP-YOLOE-s offers a different runtime and export stack in the Apache-2.0 PaddleDetection project. Verify the provenance/license of the exact weight before use. Ultralytics' AGPL distribution requires a separate licensing decision for this project. No alternative weights or new detector defaults were introduced. [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) · [PaddleDetection](https://github.com/PaddlePaddle/PaddleDetection) · [Ultralytics license](https://github.com/ultralytics/ultralytics/blob/main/LICENSE)

## Reproduce and extend

Run from the repository root using the existing Windows application and recognition requirements. MediaPipe is unchanged. The optional benchmark uses LiteRT 2.4.1, TrackEval 1.3.0, psutil 7.1.3 and the existing equipment environment with LibreYOLO 1.6.0, ONNX and ONNX Runtime. Installing optional benchmark packages in a local dependency directory keeps the application environment unchanged.

```powershell
$python = ".\.venv-v2-clean\Scripts\python.exe"
$root = "artifacts/phase8"
& $python -m pip install --no-deps --target "$root/pose-deps" ai-edge-litert==2.4.1 trackeval==1.3.0 psutil==7.1.3
$env:PYTHONPATH = "$PWD/$root/pose-deps"
curl.exe -fL "https://tfhub.dev/google/lite-model/movenet/singlepose/lightning/tflite/float16/4?lite-format=tflite" -o models/movenet-lightning-fp16.tflite
Get-FileHash models/movenet-lightning-fp16.tflite
& $python -m evaluation.phase8_mmfit
& $python -m evaluation.phase8_benchmark evaluation/results/phase8_reviewed_cohort.json "$root/real-benchmark-rerun.json" --movenet models/movenet-lightning-fp16.tflite --recognition artifacts/phase4/models/logistic.pt
& $python -m evaluation.phase8_people evaluation/results/phase8_person_reference.json "$root/person-benchmark-rerun.json" --fetch
& $python -m evaluation.phase8_dashboard_smoke artifacts/phase31/bodyweight-squat-eval.avi "$root/dashboard-smoke-rerun.json"
& $python -m evaluation.phase8_equipment cvat artifacts/real-validation/cvat-expansion-training.zip "$root/cvat-rerun"
& $python -m evaluation.phase8_equipment validation artifacts/real-validation/equipment-pilot-reviewed/yolo artifacts/real-validation/real-yolox-nano/training/weights/best.pt "$root/equipment-rerun"
```

The expected MoveNet SHA-256 is `0fac2226112d0371903ca86e3853cec24ef603a0b2f96f589b180f0ebdd135ab`. Run the equipment validation command in the separate Phase 7 CPU training environment with the packages above. The native MediaPipe model and other historical benchmark footage can be prepared from [V2](V2.md), [the real-validation guide](REAL_VALIDATION.md), and the [source log](../WORKLOG.md). The aggregate command is `python -m evaluation.phase8_summary artifacts/phase8 artifacts/phase8/summary-rerun.json`. It reads the original artifact filenames listed in the aggregator.

### Annotation and GPU handoff

1. Start with `artifacts/phase8/cvat-review-packets/`. Create one CVAT image task per chosen group ZIP with `dumbbell` and `barbell` rectangle labels. Maintain the provided review CSV. Export COCO 1.0, independently review ambiguous and negative frames, then use the existing audited grouping and staging commands. Preserve a separate local test. [CVAT COCO instructions](https://docs.cvat.ai/docs/manual/advanced/formats/format-coco/) · [FitVision conversion and staging](EQUIPMENT.md#collect-and-annotate)
2. Upload `artifacts/phase8/fitvision-equipment-source.zip` and the newly generated `training-package/` into a private Kaggle input dataset. Import the [Phase 8 notebook](../notebooks/fitvision_phase8_equipment_kaggle.ipynb), attach the input, enable a GPU and Internet and run all cells. The notebook writes checkpoints, ONNX exports, validation thresholds and the comparison to `/kaggle/working/fitvision-phase8-equipment-run`. Select settings with development evidence before scoring any new test locally. Kaggle execution awaits the reviewed expansion.
3. For phase ground truth, annotate half-open contiguous `[start_ms, end_ms, label]` spans and preserve uncertain spans as unscored. Use the checked-in [cohort schema](../evaluation/results/phase8_reviewed_cohort.json) with source group, subject, media SHA-256, license and camera view. Ask a second reviewer to mark boundaries without model output. Separate original sources and subjects before extracting overlapping clips. Train a small temporal model only after confirming coverage of phase classes and camera views in each required split. For more tracking evidence, annotate anonymous person boxes through a complete overlap, loss and reacquisition sequence.

## Release checks

The Windows suite passed **154 tests** and `pip check`. Four V1 CLI exports matched the preserved release byte for byte on the 70-frame clip, with four reps in both runs. The coaching CLI processed a real input. Streamlit processed a real upload with coaching, estimated 3D and person tracking, rendered the selected anonymous track with 67 estimated 3D frames and exposed the movement JSON report. Phase 7 metrics and model artifacts remain intact.

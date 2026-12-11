# Phase 9 · Accuracy, robustness and generalization

Phase 9 starts from Phase 8 commit `2547cb7`. All experiments run through the opt-in research modules and evaluation scripts. V1, V2, and Phase 8 defaults continue to use their original estimator, checkpoints and settings.

[Machine-readable results](../evaluation/results/phase9_summary.json) · [External source inventory](../evaluation/results/phase9_external_inventory.json) · [New motion labels](../evaluation/results/phase9_fresh_phases.json)

## Cohorts and splits

Recognition fits on **275 windows from five MM-Fit participants/recordings**. Weight selection and calibration use **110 windows from two other participants/recordings**. The 154-window historical internal test and previously scored 154-window external diagnostic remain separate. The newly downloaded w03, w04 and w06 sessions contribute 165 windows from two people already in V1 training according to the authors' participant map. They are a same-participant recording diagnostic. [MM-Fit dataset](https://mmfit.github.io/) · [RGB license and release](https://zenodo.org/records/7672767)

The fresh external cohort contains **174 windows in seven reviewed clips and three conservative production/person groups**, disjoint from recognition development and historical external sources. It has 76 squat, 23 curl, 21 press, and 54 idle/unsupported windows. The three supported activities share one conservative Quantico production/person group. One standing clip supplies rest and two separate groups supply unsupported push-ups. The curl uses suspension straps. Two split-screen clips were cropped to a single view. A source titled “Dumbbell Bicep Curl” showed a dumbbell pullover on inspection and was excluded. The asset inventory records checked hashes, license, original time spans and crop coordinates. [DVIDS public-use terms](https://www.dvidshub.net/about/copyright) · [Squat](https://www.dvidshub.net/video/737860/7-foundational-movements-squat) · [Shoulder press](https://www.dvidshub.net/video/636933/dumbbell-shoulder-press) · [Suspension curl](https://www.dvidshub.net/video/640262/trx-bicep-curls)

## Pose estimator and filters

Adaptive ROI periodically runs full-frame IMAGE inference and falls back when usable torso landmarks disappear. The matched full-frame IMAGE baseline distinguishes this change from using VIDEO mode. One Euro, constant-velocity Kalman, confidence filtering, and confidence-weighted temporal fusion are causal. Short-gap interpolation and centered quadratic Savitzky–Golay are offline. No extrapolated pose points enter the causal count.

| Method | Mean clip keypoint coverage | Count MAE on 3 annotated clips | Mean clip CPU p50 | Historical projected angle MAE, 6 marks |
| --- | ---: | ---: | ---: | ---: |
| VIDEO baseline | 79.2% | 0.33 | 25.9 ms | 6.36° |
| Confidence filter | 78.2% | 0.33 | 26.1 ms | 6.36° |
| One Euro | 78.2% | 0.33 | 26.9 ms | 7.04° |
| Kalman | 78.1% | 0.33 | 28.1 ms | 7.71° |
| Confidence-aware fusion | 78.1% | 0.33 | 26.7 ms | 5.98° |
| Short-gap interpolation | 78.2% | 0.33 | 26.1 ms | 6.36° |
| Savitzky–Golay | 78.2% | 0.33 | 27.9 ms | 5.85° |
| Full-frame IMAGE | 78.8% | 0.33 | 48.1 ms | 17.44° |
| Adaptive ROI | 77.7% | **0.00** | 49.7 ms | 6.18° |

Adaptive ROI recovered one missed curl at nearly twice the VIDEO latency and slightly lower coverage. For the cropped curl, One Euro and Kalman reduced the quiet-period second-difference proxy from 0.00282 to 0.00095 and 0.00094 image diagonals. Both lagged the baseline by 67 ms on that trace. Quiet intervals mix actual motion and landmark jitter, and the angle reference consists of six historical hand marks in one video. On matched severe motion blur, occlusion and rotation, all post-processing methods left count MAE unchanged at 1.33, 2.00 and 0.33 respectively.

## Exercise recognition

V1 already uses body-centered, torso-scale coordinates. The new ablations compare angle-only and coordinate-only inputs, velocities, torso-axis alignment, acceleration, projected viewpoint proxies and explicit observation masks. Training-only scalers are used for all arms. The table reports macro F1 with abstentions treated as misses.

| Model or input | Historical internal | Historical external | Fresh external |
| --- | ---: | ---: | ---: |
| Frozen V1 Logistic Regression | 0.918 | 0.424 | 0.561 |
| Logistic Regression, V1 features | 0.923 | 0.395 | 0.554 |
| Random Forest | 0.848 | 0.261 | 0.318 |
| LightGBM | 0.583 | 0.048 | 0.336 |
| GRU | 0.855 | 0.230 | 0.610 |
| TCN | 0.939 | 0.249 | 0.608 |
| Logistic Regression, angles | 0.915 | 0.397 | 0.596 |
| Logistic Regression, orientation alignment | 0.930 | 0.430 | 0.671 |
| Logistic Regression, expanded | 0.924 | 0.387 | 0.722 |
| Expanded without masks | 0.926 | 0.429 | 0.597 |
| Expanded without viewpoint proxies | 0.924 | 0.402 | 0.713 |
| Expanded without acceleration | 0.928 | 0.429 | 0.670 |

Observed feature coverage was **92.8% historically in-domain**, **52.1% in the original external diagnostic**, and **84.4% in the new clips**. Missingness explains part of the historical degradation. Strong same-participant results and disagreement among architectures also point to transfer limits. The expanded arm improved on the fresh cohort while losing ground on the original external cohort. Its paired **forced-decision** macro F1 gain over frozen V1 was **+0.139**, with a source-grouped percentile interval **[−0.027, +0.857]** over three groups. The interval includes zero and is unstable because one group supplies all supported movements. The accuracy–latency frontier uses batched CPU cost per window, with pose and decoding excluded. [LightGBM license and package metadata](https://github.com/lightgbm-org/LightGBM/blob/main/python-package/pyproject.toml)

## Phase and viewpoint recognition

Phase reference spans are approximate visual marks. Frames within 180 ms of reference edges are excluded from frame metrics. The historical comparison uses matched sampling across seven methods. Fresh phase and viewpoint examples come from three clips in a single independent production.

| Phase decoder | Historical macro F1 | Fresh macro F1, 174 frames | Fresh matched boundaries | Fresh boundary MAE on matches |
| --- | ---: | ---: | ---: | ---: |
| Phase 8 state machine | 0.477 | 0.559 | 0 | — |
| Fixed velocity | 0.567 | 0.486 | 8 | 171 ms |
| Adaptive velocity | 0.575 | 0.500 | 8 | 174 ms |
| Adaptive plus hysteresis | 0.575 | 0.498 | 8 | 209 ms |
| Causal HMM | 0.480 | 0.359 | 5 | 330 ms |
| Offline HMM | 0.528 | 0.441 | 4 | 340 ms |
| Offline cyclic DTW | 0.656 | 0.699 | 15 | 310 ms |

The state machine's dwell can insert a transition where the reference changes directly between active phases, which hurts exact boundary matches. DTW gives better classification and matching coverage while using future observations and missing some timings by more. A learned phase model awaits source-disjoint annotations with adequate representation of pauses, reversals, rests and transitions. Per-class recall and signed detection delay are in the JSON.

Estimated 3D shoulder/hip yaw produced **0.761 historical viewpoint accuracy** versus **0.151** for Phase 8. In the fresh 84-frame cohort, temporal 3D reached **0.988 accuracy** versus **0.488** for Phase 8 and **0.500** for temporal 2D. At threshold 0.80, temporal 3D accepted **64.3%** of frames with 100% selective accuracy in this cohort. Front, side and oblique are labeled. The unknown gate is tested, while an annotated unknown/back-facing cohort and calibrated camera measurements remain open.

## Exercise segmentation and anonymous tracking

Temperature scaling and the operating threshold are fit on validation only. Comparisons include raw windows, exponential smoothing, persistence-based changes, causal HMM, offline minimum-duration decoding, and confidence/margin rejection. Rest requires independent stillness. Offline duration decoding increased fresh clip segment F1 from **0.143 to 0.231** at IoU ≥0.50, matching **3/7 spans** with **1,050 ms** boundary MAE on those matches. Both that arm and the frozen baseline accepted **58.3% of 48 unsupported windows** as supported activity. Change persistence reduced this to **56.3%**. The historical natural workout and synthetic hard cuts are separate results. Longer independent sequences with multiple supported and unsupported exercises remain open.

On the historically scored DVIDS diagnostic (90 frames, six labeled frames, 12 boxes), crop recovery improved Kalman **HOTA 0.451 → 0.513** and **IDF1 0.556 → 0.583**. **MOTA fell 0.500 → 0.167**, misses changed from six to five, false positives from zero to five, and both modes recorded zero identity switches. Decode and proposal throughput fell **15.72 → 3.43 FPS**, with measured process peak RSS **172 → 212 MiB**. HOG missed all 12 annotations on this upper-body crop. Greedy, Kalman, extended gap and two-pass recovery are compared on the same proposal streams and a separate 48-frame synthetic crossing. Real long occlusion and re-entry need densely annotated sequences. Track IDs are anonymous and session-local.

## Equipment and synthetic robustness

Image corruption levels are paired against clean frames and include horizontal motion blur, isotropic Gaussian blur, low gain, central occlusion, downsampling, JPEG, and affine rotation. Rotated equipment annotations are transformed and converted to an enclosing axis-aligned box. Occluded target annotations persist as a stress condition. Three real archived workout clips and 11 historical equipment validation images were reused for these synthetic tests. They provide no measure of natural corruption generalization.

- Severe occlusion reduced pose coverage **77.3% → 57.5%** and increased count MAE **0.33 → 2.00**. Frozen recognition window accuracy fell **23.5% → 2.0%**. Severe Gaussian blur reduced pose coverage to **53.2%**.
- Equipment clean mAP@50 was **0.425**. Severe motion blur, Gaussian blur, darkness, and camera rotation yielded **0.013**, **0.003**, **0.000**, and **0.011** on the same validation images.
- Full-frame inference plus overlapping tiles matched **10/17 small boxes**, up from **5/17** at the development operating points. Size is measured in full-frame model-input pixels, with small area below 32×32. Recall increased **0.409 → 0.636**, while precision fell **0.158 → 0.086**, mAP@50 fell **0.425 → 0.286**, and CPU p50 rose **25.7 → 135.5 ms**. Thresholds also changed, so the operating-point gains are not attributable to the crop alone.
- Train-only mining flagged all seven reviewed training negatives from one production. Class counts are nominally balanced, while scene and projected-scale diversity remain uneven. The existing **153 candidate frames** remain unreviewed and supply zero new accepted annotations. The validation sweep did not access the previously scored equipment test. The GPU notebook prepares scale/mosaic experiments for reviewed data. YOLOX-Tiny offers an Apache-noticed alternative and RTMDet-tiny requires exact weight-rights and export verification before comparison. [YOLOX-Tiny notice](https://github.com/openvinotoolkit/open_model_zoo/blob/master/models/public/yolox-tiny/README.md) · [RTMDet model zoo](https://github.com/open-mmlab/mmyolo/blob/main/docs/en/model_zoo.md)

## Promotion criteria

These are proposed future release gates. Register latency and coverage tolerances before a new final test.

| Candidate | Required evidence |
| --- | --- |
| Crop, confidence gating, One Euro, Kalman and fusion | Lower paired angle or counting error on independently annotated multi-view and occluded clips. Compare equal-coverage errors and live boundary delay within one frame of the baseline, alongside CPU p95. |
| Offline interpolation and Savitzky–Golay | Lower independent angle and event-boundary error, with reconstructed coverage separately identified and gaps outside the validated horizon left missing. |
| Recognition architectures and feature ablations | A positive grouped macro-F1 improvement across new people and productions, each class covered in several groups. Require stable selective coverage and unsupported rejection. |
| Adaptive phases, hysteresis, HMM and DTW | Better independent class recall and more matched boundaries with acceptable absolute timing. Measure real-time delay for causal arms and report offline arms separately. |
| Viewpoint geometry and aggregation | Better selective accuracy at a preregistered coverage on independent camera setups with sufficient front, side, oblique, unknown and back-facing examples. |
| Segmentation smoothing, persistence, duration and calibration | Higher segment F1/IoU with lower unsupported acceptance and comparable boundary error on independent continuous recordings. |
| Tiling, augmentation, mining and alternative equipment models | Small-object AP or recall gains at matched precision, sustainable latency, and verified provenance on a sealed new test after validation-only selection. |
| Anonymous person proposals and recovery | Gains in IDF1/HOTA with no MOTA, false-positive or identity-switch regression on several dense crossing/re-entry recordings and within the deployment CPU budget. |

## Reproduce and hand off

Use the existing Windows app/recognition environment from the repo root. Install the optional LightGBM 4.6.0 wheel in a local target, and expose TrackEval/psutil for people scoring and ONNX Runtime/pycocotools for equipment. Existing V2 and Phase 8 guides cover the model and historical input paths. Use fresh output paths when repeating commands.

```powershell
$python = ".\.venv-v2-clean\Scripts\python.exe"
$root = "artifacts/phase9"
& $python -m pip install --no-deps --target "$root/deps" lightgbm==4.6.0
$env:PYTHONPATH = "$PWD/$root/deps"
& $python -m evaluation.phase9_acquire "$root/fresh"
& $python -m evaluation.phase9_media evaluation/results/phase9_external_inventory.json "$root/external" --fetch
& $python -m evaluation.phase9_windows $root
& $python -m evaluation.phase9_recognition "$root/recognition.json" --independent "$root/external/windows.npz" --same-subject-diagnostic "$root/fresh/same-subject-windows.npz"
& $python -m evaluation.phase9_pose "$root/pose-filters.json" --mode filters
& $python -m evaluation.phase9_pose "$root/pose-corruptions.json" --mode corruptions
& $python -m evaluation.phase9_pose "$root/pose-filter-stress.json" --mode stress
& $python -m evaluation.phase9_fresh_motion "$root/external/verified-clips.json" evaluation/results/phase9_fresh_phases.json "$root/fresh-motion.json"
& $python -m evaluation.phase9_segmentation "$root/external/verified-clips.json" "$root/segmentation.json"
& $python -m evaluation.phase9_people evaluation/results/phase8_person_reference.json "$root/people.json"
& $python -m evaluation.phase9_equipment artifacts/real-validation/equipment-pilot-reviewed/yolo artifacts/real-validation/real-yolox-nano/equipment.onnx artifacts/real-validation/validation-selection.json "$root/equipment-final.json"
& $python -m evaluation.phase9_report $root "$root/summary-rerun.json" "$root/plots-rerun"
```

The local `artifacts/phase9/report/` directory contains the paired corruption curves, accuracy–latency and abstention plot, and categorized failure report. Source-report digests are recorded in the tracked summary.

1. Use the existing `artifacts/phase8/cvat-review-packets/` ZIPs with `dumbbell` and `barbell` rectangle labels, review all positives and explicit negatives, and retain source groups in the export. The training hard negatives in the report are a review queue. Follow the existing COCO conversion and packaging commands. Freeze a separate final test. [CVAT workflow](EQUIPMENT.md#collect-and-annotate)
2. Upload the reviewed `training-package/` and `artifacts/phase9/fitvision-equipment-source.zip` as siblings in a private Kaggle dataset. Import the [Phase 9 notebook](../notebooks/fitvision_phase9_equipment_kaggle.ipynb), attach the input, enable GPU and Internet, and run all cells. Download `/kaggle/working/fitvision-phase9-equipment-run`, including checkpoints, thresholds and the validation tiling report. Notebook syntax was checked locally. GPU execution awaits the reviewed expansion.
3. For movement work, annotate half-open phase spans, camera views including unknown, and anonymous person identities through occlusion. Use a second reviewer, preserve uncertain regions as unscored, and assign source and subject groups before forming overlapping windows.

## Regression

The complete Windows suite passed **170 tests** and `pip check`. The real 70-frame V1 regression clip produced four reps and byte-identical landmark, feature, repetition and summary exports. Phase 8 and the V2 release tag are preserved.

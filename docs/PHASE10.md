# Phase 10 · Dataset engineering and independent validation

Phase 10 added reusable data, training and evaluation tools. Six exercise classifiers and two detector check runs were trained locally. Independent scores are available for exercise recognition, human pose, viewpoint, person tracking and segmentation. The CVAT expansion and GPU matrix are ready for annotation and reviewed data. The application continues to use its existing defaults. [Machine-readable summary](../evaluation/results/phase10_summary.json) · [Registered promotion gates](../evaluation/results/phase10_promotion_policy.json)

## Data and provenance

The registry documents 15 sources and the checks that determined what could enter an experiment. MM-Fit RGB provides CC BY 4.0 development data with annotated exercise sets and participant-to-session mapping. DVIDS was accepted per asset where the original public-domain notice was verified. The independently scored COCO sports-photo sample contains 18 Flickr photographers. Original photo-specific Creative Commons licenses and COCO labels were verified before use. Exact hashes and a 64-bit dHash screen found no matches within the 18 images or against the prior 16 photos at distance five or below. Different photographers reduce source overlap. Person-level overlap with public pretrained model training is unverified. [Dataset registry](../evaluation/results/phase10_dataset_registry.json) · [Photo attribution](../evaluation/results/phase10_coco_review.json) · [Duplicate screen](../evaluation/results/phase10_coco_integrity.json)

Fit3D, Fitness-AQA, EgoExo-Fitness, FineGym, RepCount, LVIS, Open Images, Objects365, PoseTrack, MOT17, SportsMOT and catalog-only equipment collections remain subject to their recorded access, annotation, license and grouping restrictions. Published set or repetition boundaries do not serve as six-state phase labels. The Open Images audit located 109 dumbbell boxes across 19 official validation/test images in the previously checked release. Barbell appeared as an image-level label in that audit. Earlier LVIS review located one dumbbell and four barbell boxes across three images. These limited findings do not supply an independent reviewed detector corpus. [Dataset cards](PHASE10_DATASETS.md)

The equipment queue contains **165 candidate images in 19 source groups**. It includes 153 legacy expansion candidates and 12 new provenance-checked DVIDS photos. The provisional assignment is 160 train, 2 validation and 3 sealed-test candidates. The train-only draft XML contains 328 model proposals. **Zero expansion images or boxes are accepted.** The sealed-test candidate packets contain pixels for manual review and no model proposals. The three candidate frames cannot serve as a test corpus by themselves. [Candidate inventory](../evaluation/results/phase10_equipment_candidates.json) · [Packet manifest](../evaluation/results/phase10_equipment_annotation_summary.json)

## Measured results

### Exercise recognition

Training used 594 windows from 11 subject groups and 12 recording groups. Validation used 110 windows and calibration used 154, with disjoint subject and source IDs across roles. The 53 final windows cover four manually labeled clips across three new productions. There were 15 curl windows, 21 squat windows and 17 idle/other windows, including ten unsupported push-up windows. No fresh shoulder-press segment cleared review. Results use F1 over classes present in the reference and count abstentions as missed predictions. Windows within a clip overlap. The paired bootstrap resamples productions. [Training and export evidence](../evaluation/results/phase10_recognition_training.json) · [Independent scores and confusions](../evaluation/results/phase10_recognition.json)

| Arm | Forced macro F1 | Macro F1 | Coverage | Unsupported accepted | Warm CPU p95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen V1 logistic | 0.327 | 0.279 | 92.5% | 10/10 | — |
| Logistic retrain | 0.619 | 0.535 | 71.7% | 8/10 | 0.73 ms |
| LightGBM, validation-selected | 0.313 | 0.317 | 94.3% | 6/10 | 1.22 ms |
| GRU | 0.615 | 0.630 | 94.3% | 7/10 | 1.97 ms |
| TCN | 0.077 | 0.022 | 92.5% | 8/10 | 1.24 ms |
| Transformer | 0.182 | 0.187 | 73.6% | 2/10 | 1.44 ms |
| Skeleton graph | 0.183 | 0.152 | 81.1% | 2/10 | 0.88 ms |

LightGBM's paired macro-F1 difference from the frozen baseline was +0.037 with a 95% grouped percentile interval from −0.125 to +0.333. Its forced-choice gain was negative. GRU led descriptively on the external set and failed unsupported rejection. That observation cannot be used to choose a candidate for the same test set. Logistic, Transformer and skeleton graph exported to ONNX with identical top classes on the 40-window validation probe; maximum probability error was below 8.2e-7. LightGBM remains a native checkpoint. [Model cards](PHASE10_MODELS.md)

### Equipment detection

Nano and Tiny trained on the same historical 320 px CPU check, with a cap of eight epochs and early stopping. Training used 37 reviewed images and 40 boxes, including seven negatives. Validation used 11 images and 22 boxes in two source groups. At the registered 0.15 score threshold, both had zero matches, zero recall and undefined precision with no operating-point predictions. Both recorded mAP@50 and mAP@50:95 of 0.000. The validation labels include no boxes in the absolute COCO small-object bin. These experiments exercised training and export on real reviewed data. The previously scored test was held out from the experiments. [Nano validation](../evaluation/results/phase10_nano_historical_metrics.json) · [Tiny validation](../evaluation/results/phase10_tiny_historical_metrics.json)

| Export | ORT detector p95 | Image read + detect | Raw PyTorch / ORT max box delta | Parity limit |
| --- | ---: | ---: | ---: | --- |
| YOLOX-Nano | 19.15 ms | 48.67 FPS | 0.13135 px | Failed |
| YOLOX-Tiny | 51.99 ms | 21.20 FPS | 0.00095 px | Passed |

The 0.10 px and 0.0005 score tolerances were retained. Nano's discrepancy appeared on raw coordinates and blocks that export. The historical release evidence is preserved separately. [Nano run](../evaluation/results/phase10_nano_historical_run.json) · [Tiny run](../evaluation/results/phase10_tiny_historical_run.json) · [Historical evaluation](REAL_VALIDATION.md)

### Pose, viewpoint, tracking and masks

- **Pose.** Across 799 COCO-visible joints, MediaPipe MultiPose had 30.9% confidence-filtered coverage and PCK@0.20 of 26.9%. MoveNet SinglePose reached 9.3% coverage and 9.0% PCK. Warm p95 was 61.48 versus 8.87 ms. PCK uses the square root of the reference box area and counts unmatched-person joints as misses. This whole-image multi-person comparison favors methods with more than one pose output. The results do not estimate single-person joint accuracy. [Pose and per-image evidence](../evaluation/results/phase10_pose.json)
- **Viewpoint.** One manually labeled COCO person per photo gave 3 front, 6 side, 4 oblique and 5 unknown references. Phase 8 projected geometry achieved 61.1% accuracy and 0.463 macro F1. Phase 9 2D achieved 55.6% and 0.437. Estimated 3D reached 33.3% and 0.335. At the 0.60 confidence cutoff, estimated 3D covered 72.2% with 23.1% selective accuracy. The Phase 9 improvement did not transfer to this still-image pilot. Crouching, torso twist, distant targets and cropped torsos affect the comparison. These are visual categories from one review pass. [Viewpoint matrices and coverage curves](../evaluation/results/phase10_pose.json)
- **Tracking.** One DVIDS curl sequence contributed 73 decoded frames, eight manually boxed frames and 24 visible anonymous person references. MediaPipe matched 19/24 raw person proposals. Crop recovery matched 22/24. With fixed SORT-style association, HOTA improved 0.587 to 0.639, IDF1 0.714 to 0.844 and MOTA 0.542 to 0.708. Misses fell from eight to five and switches fell from one to zero. Proposal p95 rose from 90.08 to 187.58 ms, and throughput fell from 13.05 to 8.93 FPS. The sparse sample has no sustained identity crossing. HOG found 1/24 reference persons. [Full tracker matrix and RSS](../evaluation/results/phase10_tracking.json)
- **Segmentation.** On 18 sports photos the landscape baseline scored 0.663 mean IoU, 0.776 Dice and 0.540 boundary F1 at 7.45 ms p95. General square scored 0.661, 0.769, 0.557 at 10.57 ms. Multiclass scored 0.636, 0.747, 0.589 at 159.78 ms. The multiclass arm scored 0.602 visible IoU under matched synthetic center occlusion compared with 0.501 for landscape. Paired clean-IoU intervals include zero for both alternatives. Several tiny or occluded foreground subjects were lost. [Per-photo scores and intervals](../evaluation/results/phase10_segmentation.json)
- **Movement phases.** The historical audit recovered three labeled clips from one production. It includes eccentric, concentric, pause and rest, with zero reviewed transition or unknown spans. Source- and subject-grouped phase contracts, causal GRU/TCN fitting code, and frame-boundary scoring are available. All six labels and independent development/calibration/test groups are required before learned phase performance can be measured. [Readiness report](../evaluation/results/phase10_phase_readiness.json) · [Annotation workflow](PHASE10_DATASETS.md#phase-and-viewpoint-labels)

The frozen policy requires multiple independent groups, class coverage, grouped intervals and explicit resource budgets. Recognition, viewpoint, tracking, segmentation and detector experiments each missed at least one relevant promotion gate. There is no new independently validated detector, learned phase or learned viewpoint result.

## Reproduce on Windows

Use the existing Python 3.11 V2 environment, from the repository root. Prepare the historic feature archives as described in [Phase 9](PHASE9.md#reproduce-and-hand-off). Expose compatible optional research packages in isolated local targets. For these experiments the relevant pins were LightGBM 4.6.0, ONNX Runtime 1.23.2, ONNX 1.20.1, pycocotools 2.0.11 and psutil 7.1.3. Use the existing MoveNet LiteRT, TrackEval and MediaPipe setup. Use fresh paths for each rerun.

```powershell
$python = ".\.venv-v2-clean\Scripts\python.exe"
$root = "artifacts/phase10-replay"
$env:PYTHONPATH = "$PWD/artifacts/phase9/deps;$PWD/artifacts/phase8/litert;$PWD/artifacts/phase8/trackeval;$env:TEMP/fitvision-phase7-deps"
New-Item -ItemType Directory -Force $root | Out-Null
& $python -m evaluation.phase9_media evaluation/results/phase10_recognition_inventory.json "$root/media" --fetch
& $python -m evaluation.phase10_recognition train evaluation/results/phase10_recognition_config.json "$root/media/verified-clips.json" "$root/recognition-run"
& $python -c "from evaluation.phase9_recognition import make_windows; from pathlib import Path as P; make_windows(P('$root/media/verified-clips.json'), P('$root/test.npz'), P('models/pose_landmarker_lite.task'))"
& $python -m evaluation.phase10_recognition test evaluation/results/phase10_recognition_config.json "$root/media/verified-clips.json" "$root/recognition.json" --run "$root/recognition-run" --test-windows "$root/test.npz"
$coco = "artifacts/real-validation/coco-trainval-annotations.zip"
& $python -m evaluation.phase10_coco $coco evaluation/results/phase10_coco_review.json "$root/coco"
& $python -m evaluation.phase10_pose $coco "$root/coco/manifest.json" evaluation/results/phase10_viewpoint_reference.json "$root/pose.json"
& $python -m evaluation.phase10_masks "$root/coco/manifest.json" "$root/masks.json"
& $python -m evaluation.phase10_phases "$root/phase-readiness.json" --review-template "$root/phase-review.csv"
& $python -m evaluation.phase10_report "$root/summary.json" --plots "$root/plots"
```

The mask evaluator expects the exact downloaded TFLite files at the paths declared in [the evaluator](../evaluation/phase10_masks.py). [Model locations and hashes](PHASE10_MODELS.md#pretrained-segmentation-and-pose). To reproduce tracking using the fetched original, extract the reference range to its ignored local path before running the evaluator.

```powershell
New-Item -ItemType Directory -Force artifacts/phase10 | Out-Null
& $python -c "from evaluation.phase9_media import extract; from pathlib import Path as P; extract(P('$root/media/band.mp4'), P('artifacts/phase10/tracking.avi'), 939.5, 946.8)"
& $python -m evaluation.phase10_tracking evaluation/results/phase10_tracking_reference.json "$root/tracking.json"
& $python -m evaluation.phase8_dashboard_smoke artifacts/phase10/tracking.avi "$root/dashboard.json"
& $python -m pytest -q
& $python -m pip check
```

The Windows suite passed 179 tests and the dependency check. On the published 70-frame MM-Fit regression clip the fixed counter emitted four reps. Four legacy CLI exports were byte-identical to the saved V1 output. The Streamlit test exercised real upload, processing, anonymous selection and structured downloads. [Regression digests](../evaluation/results/phase10_v1_regression.json) · [Dashboard smoke](../evaluation/results/phase10_dashboard_smoke.json) · [Release demo](DEMO.md)

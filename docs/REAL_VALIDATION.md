# FitVision V2 real-world validation release candidate

The local research release includes a real YOLOX-Nano checkpoint, a frozen evaluation protocol, and an experimental dashboard preview. The pilot missed every test dumbbell at its operating threshold. Manual exercise selection and fixed repetition counting remain the application defaults.

## Equipment sources and licensing

| Source | Verified evidence and disposition |
| --- | --- |
| Open Images | Dumbbell has a boxable class ID. Barbell is available as an image-level class. The official V5 box files contain 13 dumbbell annotations in 2 validation images and 96 in 17 test images. A number are group-of boxes (7 and 5 respectively), and the test includes one depiction flag. These counts describe released annotations, prior to asset acceptance. Per-image Flickr license, creator provenance, duplicates and the visibility of each object require review before reuse. The training annotation file was incompletely retrieved, so training statistics remain open. Independent stills can be grouped by creator, photo set, or near-duplicate cluster. [Downloads](https://storage.googleapis.com/openimages/web/download_v7.html) · [Dataset facts](https://storage.googleapis.com/openimages/web/factsfigures_v7.html) |
| LVIS V1 | Both class IDs are present. The official validation archive contains 1 barbell and 4 dumbbell annotations across 3 images. LVIS is federated and missing labels cannot certify a negative. Underlying COCO image rights apply per asset. The inspected validation set is too small to supply independent two-class validation. [Archive](https://s3-us-west-2.amazonaws.com/dl.fbaipublicfiles.com/LVIS/lvis_v1_val.json.zip) · [LVIS paper](https://arxiv.org/abs/1908.03195) · [COCO terms](https://cocodataset.org/dataset/termsofuse.htm) |
| Objects365 | The category vocabulary contains both classes. Official terms restrict use to academic purposes and prohibit distributing the images. No equipment assets or class-count claims from Objects365 are included in this release. [Download terms](https://www.objects365.org/download.html) |
| Roboflow Universe and Fit3D | Roboflow advertises CC BY 4.0 for two sizeable equipment uploads, but original asset rights and independence could not be established. Fit3D access has to be requested and reuse clearance remains open. The pilot uses neither. See the candidate counts and overlap risks in [equipment feasibility](EQUIPMENT.md#dataset-feasibility). |
| MM-Fit, Wikimedia Commons, DVIDS and CDC | Accepted selected first-party workout footage and independently sourced stills under documented CC BY, CC BY-SA or U.S. government public-domain terms. Each selected source carries a source URL, creator, rights, digest and group in the [review inventory](../evaluation/results/real_equipment_pilot_review.json). [MM-Fit RGB](https://zenodo.org/records/7672767) · [DVIDS copyright](https://www.dvidshub.net/about/copyright) |

A reviewer drew and checked tight visible bounds on deterministic contact sheets, including partial equipment, attached barbell plates and visible background equipment. A second independent annotator did not review the pilot. The inventory preserves the manual annotations and original asset attribution. It includes a range of scales, cropped and occluded examples, home and studio frames, gym clutter and independently sourced stills. DVIDS releases 517483 and 548431 share original material. Only 517483 entered the pilot. MM-Fit excerpts share their workout group, and material from the same exercise-video production was grouped conservatively. Auto-label proposals did not enter the accepted corpus. [517483](https://www.dvidshub.net/video/517483/barbell-dead-lift) · [548431](https://www.dvidshub.net/video/548431/barbell-deadlift)

| Split | Source groups | Images | Dumbbells | Barbells | Negatives |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 5 | 37 | 20 | 20 | 7 |
| Validation | 2 | 11 | 12 | 10 | 0 |
| Test | 3 | 22 | 12 | 12 | 4 |
| Total | 10 | 70 | 44 | 42 | 11 |

The audit found zero exact duplicates and zero cross-group or cross-split perceptual candidates at the configured distance. The test has one positive source group per class. All test dumbbell boxes occupy less than 1% of image area, and every test barbell box occupies at least 10%. Validation has no negatives. These differences limit what the measured scores can establish. The 1,000–3,000 image pilot target remains open. An additional local CVAT bundle contains 153 candidate images from 17 source clips, before human acceptance. These are a training expansion and contribute zero accepted boxes to the table above. [Expansion inventory](../evaluation/results/real_equipment_cvat_candidates.json)

## Detector training and frozen operating point

Transferred Apache-2.0 COCO weights into a two-class YOLOX-Nano with LibreYOLO 1.6.0 (MIT), PyTorch 2.9.1 CPU, seed 7, 320 px, batch 6, two CPU threads, SGD learning rate 0.0025, mosaic 0.25, and patience 5. Early stopping ran seven of sixteen permitted epochs. Epoch two maximized trainer validation mAP@50:95 at 0.1156 with mAP@50 of 0.3917. The exported graph, checkpoints and CSV learning curves are under `artifacts/real-validation/real-yolox-nano/`. The PNG learning curves are in the parent directory. [Pinned weights and notices](https://huggingface.co/LibreYOLO/LibreYOLOXn/tree/143ea34048ceeefceeb452132933635654a52919)

The independent operating-point evaluation used validation-only confidence 0.05 and NMS IoU 0.30, which gave validation macro F1 0.307 and 9 true positives, 48 false positives and 13 misses. The test command verified the ONNX digest and dataset manifest digest against the frozen selection before scoring.

| Test measure | Value |
| --- | ---: |
| Micro precision / recall at IoU 0.50 | 0.0889 / 0.3333 |
| mAP@50 / mAP@50:95 | 0.0875 / 0.0193 |
| Dumbbell AP@50 / AP@50:95 | 0.0010 / 0.0003 |
| Barbell AP@50 / AP@50:95 | 0.1740 / 0.0383 |
| True positives / false positives / misses | 8 / 82 / 16 |

All 12 test dumbbells were missed at the selected threshold. False positives included room and chair edges and adjacent body parts. Every test image had at least one error. The test read-and-detect throughput was 10.38 FPS. Median/p95 detector time at the lower forensic score floor was 80.6/195.0 ms. Failure overlays, the matrix, and ranked metrics are local under `artifacts/real-validation/detector-test/`.

On 11 validation frames, the same trained export matched PyTorch to within 0.0042 px and 0.000012 in absolute probability for both runtimes. Warm detection p50/p95 was 39.8/79.8 ms for ONNX Runtime and 169.6/228.1 ms for OpenCV DNN at two threads. Initialization took 355 and 379 ms respectively. ORT was selected for this pilot. Its speed here concerns isolated validation-frame inference and is separate from the full workout benchmarks.

## Real tracking and association

Two validation sources and two held-out sources supplied independently scored sparse identity frames. A shared trained-detector output cache fed each tracker across native decoded frames. Validation compared detection strides 1, 2 and 3. Greedy stride 1 had the best HOTA (0.144) and fixed the stride for all three held-out comparisons. Its validation stride 2/3 HOTA was 0.099/0.111 with serial throughput 24.77/35.72 FPS versus 12.91 FPS at stride 1. Tracks were updated on unlabelled frames and scored on labelled frames. These short traces cannot adequately assess long occlusions. [TrackEval](https://github.com/JonathonLuiten/TrackEval)

| Held-out tracker, stride 1 | MOTA | IDF1 | HOTA | Switches | Fragments | Estimated serial FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | -1.417 | 0.250 | 0.169 | 0 | 0 | 9.85 |
| Kalman/Hungarian | -1.583 | 0.100 | 0.097 | 2 | 0 | 9.78 |
| Two-pass | -1.792 | 0.100 | 0.099 | 2 | 0 | 9.72 |

Reported rate metrics are sequence means. FPS includes measured decoding, detector, and tracker stages in series, with pose and rendering excluded. Negative MOTA reflects errors exceeding the number of reference objects. Tracker settings remain experimental.

The cropped-curl diagnostic supplied oracle equipment boxes and identities, isolating association from detector error. With the existing torso gate, 0/8 wrists produced an accepted answer. The opt-in fallback uses bilateral shoulders and sufficient visible arm geometry with stricter confidence and spatial gates. Seven of eight wrists met geometric prerequisites, five were accepted, and all five were correct. A separate supine bench reference expanded the diagnostics by 12 wrists. Both configurations abstained on all 12. Sparse timestamp gaps can reset association persistence in this diagnostic. The added corpus is narrow and uses oracle tracks, so it does not establish contact recognition or full-pipeline accuracy. [Cropped reference](../evaluation/results/v2_association_reference.json) · [Bench reference](../evaluation/results/real_association_bench_reference.json)

## External exercise recognition

The frozen V1 models were evaluated on 154 overlapping windows from 9 real clips, covering six subject IDs and four production groups external to the MM-Fit pilot. There are 47 curl, 47 squat, 48 press and 12 idle windows. Mean observed feature coverage was 52.1%, compared with 92.8% in the V1 MM-Fit pilot test artifact. External coverage by class was 35.0% curls, 92.5% squats, 24.0% presses, and 72.7% idle. Window coverage describes model acceptance in the table.

| Frozen model | Accuracy | Macro F1 | Acceptance | Forced-choice macro F1 |
| --- | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.344 | 0.424 | 0.623 | 0.432 |
| GRU | 0.188 | 0.161 | 0.390 | 0.216 |
| Temporal CNN | 0.019 | 0.029 | 0.052 | 0.305 |

Many squats were mapped to idle. Crop, viewpoint, exercise variant, limited subject diversity, unequal class counts and the 1.9-second causal window are plausible contributors. The forced-choice results show threshold-related losses and substantial residual domain shift. Overlapping windows are correlated and the group count is small. Warm CPU classifier p50/p95 per window was 0.57/5.15 ms for logistic regression, 2.99/5.22 ms for GRU, and 1.72/3.75 ms for CNN, excluding pose acquisition. The five multimodal ablations remain blocked by a lack of adequate paired sources and reliable equipment measurements. [External segments](../evaluation/real_recognition_segments.csv) · [Historical in-domain results](../evaluation/results/phase4_pilot.json)

## Person segmentation

Evaluated pretrained MediaPipe Selfie Landscape at its existing 0.5 threshold on 16 COCO real sports/activity images and 27 reference people. All 16 Flickr creator IDs are distinct. The asset inventory records the original COCO image ID and current source license evidence consistent with the COCO CC BY 2.0 record. The generated manifest also records image and mask hashes. Masks are unions of person instances and images with crowd annotations are excluded. Mean per-image IoU/Dice was 0.564/0.672. Pooled pixel IoU/Dice was 0.490/0.658. Warm CPU p50/p95 was 23.3/46.9 ms. Severe failures included a distant cross-country skier (IoU 0), a dim street skateboard scene (0.029) and a clipped high-contrast skateboarder (0.144). A reference gym-mask corpus remains open. [Reviewed assets](../evaluation/results/real_coco_mask_review.json) · [Pretrained model](https://huggingface.co/litert-community/MediaPipe-ImageSegmenter-Selfie-Landscape)

## Integrated Windows CPU run

Intel Core i5-1155G7, four cores and eight logical processors. Actual trained ORT graph, two threads, 320 px, stride 1. Each configuration ran once per clip. Stage times are sensitive to concurrent load, initialization and encoding.

| Clip | Mode | Frame-loop / full FPS | Peak process RSS MiB | Fixed count / reference |
| --- | --- | ---: | ---: | ---: |
| Negative bodyweight squat | Pose | 7.55 / 3.64 | 210 | 1 / 1 |
| Negative bodyweight squat | Equipment | 3.90 / 3.37 | 280 | 1 / 1 |
| Negative bodyweight squat | Equipment + mask | 1.82 / 1.68 | 310 | 1 / 1 |
| Cropped straight-bar curl | Pose | 6.48 / 6.11 | 346 | 1 / 2 |
| Cropped straight-bar curl | Equipment | 3.48 / 3.31 | 369 | 1 / 2 |
| Cropped straight-bar curl | Equipment + mask | 1.49 / 1.47 | 425 | 1 / 2 |

Pose measurement coverage was 100% for squat and 71% for curl. Neither clip produced an equipment-verified repetition. On the known negative, equipment mode created 18 track IDs and emitted 21 held-wrist observations, a direct detector-to-association failure. Equipment-mode detector latency p50/p95 was 97.9/136.0 ms (squat) and 121.4/217.1 ms (curl). In full overlay mode, segmentation latency was 77.8/120.1 ms and 78.4/216.4 ms. These clips have repetition references but lack dense joint references across all outputs. Segmentation and recognition accuracy are measured on their dedicated datasets above.

## Reproduction

Use the existing source acquisition and Python setup in [EQUIPMENT.md](EQUIPMENT.md) and [V2.md](V2.md). Install `onnxruntime==1.23.2` and `pycocotools==2.0.11` for the real detector evaluation and `psutil==7.1.3` for profiling. Use the separate training environment with PyTorch, LibreYOLO and ONNX for fine-tuning and checkpoint parity. Local raw media paths and hashes are in the reviewed inventories. Use new output directories for reruns.

```powershell
$python = ".\.venv-v2-clean\Scripts\python.exe"
$root = "artifacts/real-validation"
$inventory = "evaluation/results/real_equipment_pilot_review.json"
$onnx = "$root/real-yolox-nano/equipment.onnx"
& $python -m evaluation.prepare_equipment_pilot $inventory "$root/pilot-repro"
& $python -m fitvision.equipment audit "$root/pilot-repro/yolo" "$root/audit-repro" --previews 20
& $python -m fitvision.equipment train "$root/training-package" "$root/cpu-repro" --device cpu --size 320 --epochs 16 --batch 6 --workers 0 --cpu-threads 2 --lr 0.0025 --mosaic 0.25 --patience 5 --seed 7
& $python -m fitvision.equipment.calibration "$root/equipment-pilot-reviewed/yolo" $onnx "$root/selection-repro.json" --size 320 --backend ort --threads 2
& $python -m fitvision.equipment.calibration "$root/equipment-pilot-reviewed/yolo" $onnx "$root/test-repro" --test-with "$root/validation-selection.json"
& $python -m evaluation.trained_runtime "$root/equipment-pilot-reviewed/yolo" "$root/real-yolox-nano/training/weights/best.pt" $onnx "$root/validation-selection.json" "$root/runtime-repro.json"
& $python -m evaluation.real_tracking $inventory $onnx "$root/validation-selection.json" "$root/tracking-val-repro.json"
& $python -m evaluation.real_tracking $inventory $onnx "$root/validation-selection.json" "$root/tracking-test-repro.json" --tracker-selection "$root/tracking-val-repro.json"
& $python -m evaluation.association artifacts/phase31/straight-curl-eval.avi evaluation/results/v2_association_reference.json "$root/association-crop-repro.json" --cropped-scale
& $python -m evaluation.association "$root/sources/yourmove-bench.webm" evaluation/results/real_association_bench_reference.json "$root/association-bench-repro.json" --cropped-scale
& $python -m evaluation.external_recognition evaluation/real_recognition_segments.csv "$root/recognition-repro"
& $python -m evaluation.prepare_coco_masks "$root/coco-trainval-annotations.zip" "$root/coco-repro" --review evaluation/results/real_coco_mask_review.json
& $python -m evaluation.segmentation "$root/coco-person/manifest.json" models/selfie_segmenter_landscape.tflite "$root/masks-repro.json" --failure-dir "$root/mask-failures-repro"
& $python -m evaluation.integrated_real $onnx "$root/validation-selection.json" "$root/integrated-repro.json"
& $python -m evaluation.aggregate_real_validation $root "$root/release-evidence-repro.json"
```

Use a Python environment containing the pinned TrackEval 1.3.0 and existing package dependencies for the tracker commands. Omit `--cropped-scale` and choose fresh output paths to reproduce the two association baselines. The segmentation preparation uses the official `annotations_trainval2017.zip`. The model, raw media, generated reports and app captures stay under ignored paths. The local aggregate `artifacts/real-validation/release-evidence-final.json` includes SHA-256 digests for the individual JSONs. Historical benchmark artifacts remain intact. [COCO annotations archive](https://images.cocodataset.org/annotations/annotations_trainval2017.zip)

### CVAT and Kaggle

1. Unpack `artifacts/real-validation/cvat-expansion-training.zip` locally. Use the training images and retain `frames.json` and `source-inventory.json` for provenance. In CVAT create an image task with rectangle labels `dumbbell` and `barbell`. Review negatives, background objects, attached plates and partial visibility. Keep filenames and review final labels before exporting COCO 1.0. To regenerate the frame staging tree, run `python -m evaluation.prepare_equipment_pilot evaluation/results/real_equipment_cvat_candidates.json artifacts/real-validation/cvat-repro --frames-only`. For a larger release, obtain independent validation and sealed test recordings with each class and negative scenes.
2. Optional proposals are available in `artifacts/real-validation/cvat-drafts/instances_train_DRAFT.json`. The smoke run produced 385 barbell and 8 dumbbell proposals across 153 images. These counts are unverified and excluded from all corpus statistics. To rerun, use `python -m evaluation.cvat_equipment_draft artifacts/real-validation/cvat-expansion/frames artifacts/real-validation/real-yolox-nano/equipment.onnx artifacts/real-validation/cvat-drafts-repro --size 320`. Import the draft as COCO. Check every proposal, remove false positives, and manually add missed objects. Manual annotation from scratch is the safer option for dumbbells given the observed recall. Merge the reviewed exports by frozen group and audit afresh before staging. See [annotation and packaging commands](EQUIPMENT.md#collect-and-annotate).
3. The current small pilot is already packaged in `artifacts/real-validation/fitvision-equipment-kaggle-inputs.zip`. Unpack it and upload its two top-level items, `fitvision-equipment-source.zip` and `training-package/`, into a private Kaggle dataset. Import [the notebook](../notebooks/fitvision_equipment_kaggle.ipynb), attach the private input, enable a GPU and Internet, and run all cells. Download `/kaggle/working/fitvision-equipment-run` with best/last checkpoints, learning curves, ONNX and validation selection. This notebook was syntax-checked locally and has yet to run on Kaggle. The ZIP permits an exact upload workflow, while the notebook defaults describe a GPU experiment distinct from the reported 320 px CPU run.
4. Run the frozen test command locally against a new, sealed test once the enlarged dataset and model decisions are final. The existing test set is now consumed for model development purposes. Reuse it only as a historical comparison, never for selecting the next candidate.

## Release verification

The fresh Windows application environment passed 136 tests and `pip check`. The preserved V1 checkout passed 95 tests. Real CLI regression against that installation produced four reps and byte-identical landmark, feature, repetition, and summary exports. The trained ORT CLI decoded and processed a real five-frame smoke sample. The dashboard smoke run exercised real video upload and analysis through a local Edge browser. Genuine captures are under `artifacts/real-validation/demo-release/`, with reproduction and attribution in [DEMO.md](DEMO.md).

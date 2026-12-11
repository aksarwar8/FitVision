# Phase 7 · Gym equipment detection

Phase 7 defines a two-class detector for dumbbells and barbells in workout video. The subsequent validation release trained a research pilot on a group-disjoint corpus of **70 images and 86 boxes**, with 37 images used for fitting. The results, dataset inventory, frozen tests and ready-to-upload Kaggle bundle are documented in [real-world validation](REAL_VALIDATION.md).

## Dataset feasibility

The table distinguishes project image counts from generated export counts. Download links for Roboflow lead to versioned export pages with format selection. The project pages identify the uploaders but do not establish original copyright or recording groups for their images.

| Candidate and download | Rights and redistribution | Published size and labels | Footage, annotation quality, and leakage |
| --- | --- | --- | --- |
| FitFuel, [All Gym Equipment](https://universe.roboflow.com/fitfuel/all-gym-equipment), [v2 export](https://universe.roboflow.com/fitfuel/all-gym-equipment/dataset/2) | Project advertises CC BY 4.0. Per-image provenance and authority to sublicense require verification. | 1,947 project images, 29 classes including Dumbbell and Barbell. V2 lists 4,717 exported images (4,341 train / 334 validation / 42 test), 640×640 stretched images, and three generated outputs per training example. COCO/YOLO bounding-box export. Total boxes and per-class counts were unverified. | Original viewpoints, gym versus product-photo mix, occlusion, object scale, box completeness, and duplicate rate were unverified. Version uses right-angle rotations. Original source grouping is unavailable, so the provided split cannot substantiate independence. |
| xiaoshis Workspace, [Gym Equipment](https://universe.roboflow.com/xiaoshis-workspace/gym-equipment-t6kck), [v1 export](https://universe.roboflow.com/xiaoshis-workspace/gym-equipment-t6kck/dataset/1) | Project advertises CC BY 4.0. Per-image origin and rights were unverified. | 10,615 project images, 58 classes including Dumbbell and Barbell. V1 lists 29,091 exported images (27,715 / 990 / 386), stretched to 640×640, plus train augmentation. COCO/YOLO bounding-box export. Total boxes and per-class counts were unverified. | Viewpoints, setting, scale, occlusion and box quality were unverified. Public split lacks original group IDs. A [second workspace mirror](https://universe.roboflow.com/vincents-workspace-i9sdt/gym-equipment-t6kck-ozofw) advertises the same 10,615 images and 58 classes. Treat these listings as potentially overlapping. |
| Strömbäck, Huang and Radu, [MM-Fit RGB release and individual downloads](https://zenodo.org/records/7672767) | CC BY 4.0 for this RGB release. Credit authors and source, link the license, and identify edits or frame extraction. | The file list contains 21 RGB MP4 files, while the release description mentions 20 sessions. The release provides footage and related exercise timing, with zero published equipment boxes. No fixed still-image dataset or box class counts. | FitVision inspected eight frames from existing Phase 4 excerpts across three workouts, w01, w12 and w20. There are visible dumbbells in curls and presses, front or slight off-center wide views, two visibly different indoor rooms, and small equipment at full-body framing. No useful barbell example appeared in the eight frames. Repeated frames and clips from a workout belong together. |
| Colossus Fitness, [EZ-bar and straight-bar curls](https://commons.wikimedia.org/wiki/File:Video_of_EZ_Bar_Curl_and_Straight_Bar_Curl.webm), [original WebM](https://upload.wikimedia.org/wikipedia/commons/e/ec/Video_of_EZ_Bar_Curl_and_Straight_Bar_Curl.webm) | CC BY 3.0 per Commons. Credit Colossus Fitness, link the license and identify edits. | One source video with both types of bar and visible dumbbell racks. No published boxes or fixed image/class counts. | The existing Phase 3.1 contact sheet shows close and waist-up views, varying orientation and scale, cropped or hand-occluded bars, and cluttered racks. One gym production with two lifters. Group every excerpt together regardless of camera cut or lifter. |
| Fieraru et al., [Fit3D overview and download request](https://fit3d.imar.ro/fit3d) | Access is by request. Training, upload and redistribution permission for this project were unverified. | Includes dumbbell and barbell exercises, multi-view RGB and human motion annotations. No published equipment box count or box class distribution established. | Controlled multi-camera sessions provide view variation. Real-gym transfer, occlusion and equipment pixel-size distributions were unverified. Group synchronized views and repeated sequences by subject or recording session if licensed. |

CC BY sharing and adaptation depend on attribution and the rights actually held by the licensor. Participant and venue permissions matter when collecting or sharing new footage. [CC BY 4.0 deed](https://creativecommons.org/licenses/by/4.0/) · [CC BY 3.0 deed](https://creativecommons.org/licenses/by/3.0/)

**Selection.** Build a manually annotated corpus led by rights-cleared gym recordings. MM-Fit is a supplemental dumbbell source. The Colossus video is one supplemental gym source for barbells and cluttered backgrounds. These two sources alone would confound class with source and setting and leave weak barbell coverage. Keep the commercial-gym material diverse across venues and independent recording groups. Reserve a posture, venue and equipment mix close to the intended deployment for the independent test.

## CPU architecture and license

| Candidate | CPU suitability and licensing |
| --- | --- |
| YOLOX-Nano | The authors report 0.91 million parameters and 1.08 GFLOPs. Start at 416×416 and check small-box recall before increasing resolution. LibreYOLO 1.6.0 code is MIT. The selected COCO checkpoint carries Apache-2.0 with LICENSE and NOTICE. [YOLOX paper](https://arxiv.org/abs/2107.08430) · [LibreYOLO 1.6.0](https://www.libreyolo.com/docs/v1.6.0) · [Pinned checkpoint and notices](https://huggingface.co/LibreYOLO/LibreYOLOXn/tree/143ea34048ceeefceeb452132933635654a52919) |
| YOLOX-Tiny | Same export family and 416×416 default. It is a larger candidate if Nano misses small or occluded objects on validation. Its LibreYOLO checkpoint also advertises Apache-2.0. [YOLOX models](https://www.libreyolo.com/docs/v1.6.0/models/yolox) |
| YOLO11n | 2.6 million parameters with an official CPU ONNX benchmark at 640 pixels. Ultralytics offers AGPL-3.0 or Enterprise licensing for its code and models. [YOLO11 metrics](https://docs.ultralytics.com/models/yolo11) · [Ultralytics license](https://www.ultralytics.com/license) |

The CPU path uses the existing OpenCV DNN and Pillow dependencies. Training adds one OpenCV wheel and a matched CUDA PyTorch/torchvision pair in an isolated Linux environment. The checkpoint download is version- and SHA-256-pinned. Retain the upstream Apache-2.0 LICENSE and NOTICE when redistributing derived weights and document fine-tuning and the training data terms. [PyTorch wheel matrix](https://pytorch.org/get-started/previous-versions/)

## Collect and annotate

1. Record rights-cleared workouts using lateral, front, rear-oblique and overhead-ish angles where appropriate. Cover loaded and unloaded straight/EZ bars, adjustable and fixed dumbbells, racks, distance and camera height, varying lighting, motion blur, cropped equipment, and both sparse and busy scenes. Include intentional negative clips with benches, plates alone, kettlebells and body-weight exercise. Capture multiple independent sessions per class and represent both classes under multiple conditions. Save a consent/rights reference, original source URL or capture ID, participant/session group and venue/view tags in the inventory.
2. Make a JSON inventory under `artifacts/phase7/`. Example record below. Give alternate views, edits, and excerpts of the same recording the same group. For repeated lifters or nearly identical setups, use subject- or venue-level groups where independence requires it. Use all three explicit split labels across the inventory, or omit every split to assign about 70/15/15 percent by group with a deterministic seed. Inspect coverage from source notes before extracting and write a new plan if coverage needs adjustment. `start_ms` and exclusive `stop_ms` are optional.
3. Create three CVAT image tasks with the files from `frames/train`, `frames/val` and `frames/test`. Keep filenames. Use rectangular boxes and the two canonical labels. Review a second pass, including negative frames, each lighting/viewpoint stratum, small objects, and crowded racks. Export each task as **COCO 1.0** and place the three annotation JSONs in `coco/` as `instances_train.json`, `instances_val.json`, and `instances_test.json`. Retain all reviewed images in each JSON, including negatives. If a frame is unreviewable, omit it from the CVAT export and pass `--exclude exclusions.json` with a filename-to-reason object. Keep those reasons with the dataset. [CVAT COCO format](https://docs.cvat.ai/docs/dataset_management/formats/format-coco/) · [CVAT export steps](https://docs.cvat.ai/docs/dataset_management/export-datasets/)
4. Convert, audit, and inspect the previews and `near-duplicates.jsonl`. Exact image content is rejected if it survives extraction. The perceptual check reports cross-group dHash matches within four bits, with a cross-split flag. Compare candidate pairs side by side and review provenance for re-encoded, cropped, or overlaid duplicates that this hash can miss. Resolve any cross-split duplicates or related recordings at the source-group level and regenerate. An optional `--mapping categories.json` maps original category strings to `"dumbbell"`, `"barbell"`, or `null` for an intentionally excluded category. Unknown categories fail by default.
5. Review rights, class counts, group coverage, label quality and duplicate cases before writing `review.json`. Include the audit's `manifest_sha256`, the SHA-256 of `stats.json` as `stats_sha256`, `"approved": true`, and substantive `review_notes` recording dataset suitability and duplicate dispositions. Stage the reviewed data for Kaggle. The stage includes train/validation media, the manifest for split provenance, and the audit and review. Keep all artifacts and the independent test images/labels local under ignored paths. Use pseudonymous inventory IDs and rights references where the manifest will be uploaded.

```json
[
  {
    "source_id": "mmfit-w00",
    "group": "mmfit-participant-02",
    "video": "raw/w00_rgb.mp4",
    "license": "CC BY 4.0",
    "provenance": "David Strömbäck, Sangxia Huang and Valentin Radu. https://zenodo.org/records/7672767",
    "view": "left-rgb"
  }
]
```

This shows one record. A usable inventory requires at least three independent groups with suitable representation in every split.

```powershell
$python = ".\.venv\Scripts\python.exe"
$phase = "artifacts/phase7"
New-Item -ItemType Directory -Force "$phase/raw" | Out-Null
& $python -m fitvision.equipment download-mmfit w00 faa0eadb0766a982d6c58f9a900dba48 "$phase/raw/w00_rgb.mp4"
& $python -m fitvision.equipment plan "$phase/inventory.json" "$phase/plan.json" --seed 7
& $python -m fitvision.equipment extract "$phase/plan.json" "$phase/frames" --interval-ms 750
& $python -m fitvision.equipment convert "$phase/frames" "$phase/coco" "$phase/yolo"
& $python -m fitvision.equipment audit "$phase/yolo" "$phase/audit" --previews 20
Get-FileHash "$phase/audit/stats.json" -Algorithm SHA256
& $python -m fitvision.equipment stage-training "$phase/yolo" "$phase/audit/stats.json" "$phase/review.json" "$phase/training-package"
```

The existing [V1 acquisition recipe](../WORKLOG.md#phase-31--adaptive-counting-and-paired-evaluation) provides the Colossus download. Its inspected original SHA-256 is `a8c89f5a9d41b8e459892cb149c0a90ff2694165aabdbab9b6e801175eb2d5e27`. Each generated run uses a fresh output path.

### Bounding-box policy

- **Dumbbell** means one recognizable individual implement. Box two dumbbells separately. For partial visibility, use a tight rectangle around the visible extent if a head/handle or other features identify the implement. Include visible parts of the same implement if a hand divides it.
- **Barbell** includes straight, EZ, preloaded, and plate-loaded free bars. One box covers the visible shaft, collars and attached plates. Loose plates and fixed machine handles are outside the class. A clearly recognizable cropped shaft and loaded end count as one box.
- **Occlusion and truncation** use a visible-extent rule. Do not extrapolate past the image boundaries or beyond a hidden end. Mark severe cases for review. Exclude frames where a likely target cannot be reliably identified and would create an ambiguous negative.
- **Background equipment** follows the same class and visibility rules, including identifiable equipment on racks or the floor. Individual discernible objects receive individual boxes. Tiny, ambiguous material that cannot be labeled consistently is reviewed and may require excluding the frame. Empty label files denote reviewed negatives.
- **Quality review** spot-check tightness, class agreement, edge clipping, empty images and crowded negatives. Track rejected frames, coverage by class and group, positive/negative counts and relative box-area buckets. Compare results across small boxes, distant views and partial visibility during failure review.

## Kaggle handoff

1. Prepare the reviewed `training-package` above. From the repository root create the source archive. The source zip contains the local Phase 7 implementation and avoids requiring a GitHub push.

   ```powershell
   Compress-Archive -Path src,requirements-equipment-training.txt -DestinationPath artifacts/phase7/fitvision-equipment-source.zip
   ```
2. Create a **private** Kaggle dataset with `fitvision-equipment-source.zip` and the contents of `training-package/` under a directory called `training-package`. Use only media cleared for Kaggle processing. The expected mounted dataset is `/kaggle/input/fitvision-equipment-inputs`. The notebook also searches nested mount paths by finding the source archive. [Kaggle datasets](https://www.kaggle.com/docs/datasets)
3. Import [fitvision_equipment_kaggle.ipynb](../notebooks/fitvision_equipment_kaggle.ipynb) into a private Kaggle notebook, add the dataset, enable Internet, and choose a GPU accelerator. The notebook uses one GPU. Run all cells. Edit `DATA` in the configuration cell if Kaggle mounts the training package elsewhere. Keep this notebook run private. [Kaggle notebooks](https://www.kaggle.com/docs/notebooks)
4. Download the output directory `fitvision-equipment-run` from the completed version. It contains the validation-selected `training/weights/best.pt`, `last.pt`, periodic checkpoints, `metrics.json`, `run.json`, `equipment.onnx`, `export.json` and the matching audit and review files. The seed controls initialization and data randomness. `run.json` records the CUDA/GPU and package details needed when comparing results across hardware and software stacks.

## Evaluate and use the exported model

Run validation first to select resolution, confidence and NMS with deployment use in mind. Fix the exported model and chosen thresholds before scoring test. CPU evaluation requires `pycocotools` as an optional addition to the existing runtime. OpenCV handles preview and webcam input.

```powershell
& $python -m pip install pycocotools==2.0.11
& $python -m pip check
$model = "$phase/fitvision-equipment-run/equipment.onnx"
& $python -m fitvision.equipment evaluate "$phase/yolo" $model "$phase/validation" --split val --size 416 --confidence 0.25 --nms 0.45
& $python -m fitvision.equipment evaluate "$phase/yolo" $model "$phase/test" --split test --size 416 --confidence 0.25 --nms 0.45
& $python -m fitvision.equipment detect $model --video artifacts/squat.webm --size 416
& $python -m fitvision.equipment detect $model --camera 0 --size 416
& $python -m fitvision.equipment detect $model --video artifacts/squat.webm --no-display --jsonl "$phase/detections.jsonl"
```

The commands show the initial thresholds. Substitute the validation-selected settings and the resolution in `export.json`. COCO AP uses ranked detections down to score 0.001 with standard IoU 0.50:0.95 and COCO maxDets 100. Precision and recall use independent, score-ordered class matches at IoU 0.50. The confusion matrix uses class-agnostic IoU assignment and includes background, with truth on rows. `errors.json` lists false positives and missed boxes. Failure overlays mark missed ground truth and unmatched predictions. CPU latency includes preprocessing, network and NMS at the AP score floor. End-to-end evaluation FPS includes file reads, decode and detection at the operating score threshold. Run the streaming command for capture, rendering, and export throughput in the intended mode.

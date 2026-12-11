# Phase 10 dataset cards and annotation handoff

The registry records dataset access, original annotation types, rights, source grouping and the decision for each source. Treat license terms that apply to pixels, annotation packages and pretrained weights separately. A publicly visible image or video can have distribution restrictions. [Registry](../evaluation/results/phase10_dataset_registry.json)

| Use | Accepted evidence | Limits |
| --- | --- | --- |
| Exercise recognition development | MM-Fit RGB grouped by author-provided participant IDs, plus historical licensed diagnostic clips remapped to development | Exercise-set labels and pose-derived features. Training includes 11 subject groups; validation and calibration remain mostly MM-Fit. |
| Independent exercise recognition | Four manually labeled clips from three new DVIDS productions | Exercise-level review. No shoulder press in the fresh cohort. Unsupported push-ups and rest are separate subtypes of idle/other. |
| Equipment | Existing reviewed V2 development pilot and a separate 165-image candidate queue | DVIDS candidates have item-specific rights. All expansion boxes are awaiting review. Legacy test remains historical and excluded from tuning. |
| Pose and segmentation | COCO val2017 official visible keypoints and instance masks for 18 individually attributed sports photos | Photo-level evidence. Subjects and model pretraining overlap are unverified. Images and masks stay local. |
| Viewpoint | One visually reviewed torso label per fresh COCO photo | Coarse judgments from one reviewer. Unknown includes ambiguity and insufficient visible torso. |
| Person tracking | Three anonymous identities across eight labeled frames of one public-domain DVIDS clip | Sparse boxes, no dense crossing or re-entry. PoseTrack, MOT17 and SportsMOT archives were not used. |
| Movement phase | Three existing diagnostic clips | Four observed labels from one source group. No reviewed phase training, validation, calibration or sealed test cohorts. |

## Equipment review

First fetch the 12 individual DVIDS images named in the machine-readable inventory. `packet` verifies each original SHA-256. Restore the legacy candidate archive from the [V2 acquisition workflow](REAL_VALIDATION.md), or reuse the local copy. Generate packets in a private directory. The optional model is the frozen V2 Nano export, used only to draft train rectangles. [Asset inventory](../evaluation/results/phase10_equipment_candidates.json)

```powershell
$python = ".\.venv-v2-clean\Scripts\python.exe"
$root = "artifacts/phase10"
Get-Content evaluation/results/phase10_equipment_candidates.json -Raw | ConvertFrom-Json | ForEach-Object {
    New-Item -ItemType Directory -Force (Split-Path $_.image) | Out-Null
    if (-not (Test-Path -LiteralPath $_.image)) {
        Invoke-WebRequest -Uri $_.download -OutFile $_.image -UseBasicParsing
    }
}
& $python -m evaluation.phase10_cvat artifacts/real-validation/cvat-expansion-training.zip evaluation/results/phase10_equipment_candidates.json "$root/cvat-review" --model artifacts/real-validation/real-yolox-nano/equipment.onnx
```

1. Create separate CVAT projects for train, validation and test. Each project's two rectangle labels are `dumbbell` and `barbell`. Add segments from new sites, independent recording sessions and previously unsampled equipment designs. Add hard negatives such as empty racks, kettlebells, handles and other confusers. Keep related asset series and repeat participants together. Assign groups before sampling frames.
2. Create an image task per packet using `images.zip`. Optionally import `DRAFT-cvat.xml` in CVAT for images format on the train task. Review the original pixels, correct every draft and add absent targets. Small means visible and recognizable equipment. Frame a loaded barbell as a single assembly, including plates. For partially visible equipment box the visible extent and mark occlusion in CVAT. Flag ambiguous or unlabeled targets for review. Include fully reviewed equipment-free negatives with empty annotations.
3. Record `accept` or `reject` in each `review.csv`, the independent second reviewer, and `negative_confirmed=yes/no`. Use separate graders where possible. Assemble accepted frames from the immutable packet indexes. In CVAT export COCO Instances per split. Copy each merged split export into the flat `coco` directory as `instances_train.json`, `instances_val.json` and `instances_test.json`. Include every accepted image in the COCO images list even if it has no boxes, and exclude rejected or unreviewed images. The converter rejects list or negative-label disagreement. For multiple task exports use a split-level CVAT project export, or remap image and annotation IDs when merging and keep class names constant.
4. Audit grouped leakage, false negatives in empty labels, dHash pairs, class/size/venue distribution and annotation completeness. Resolve cross-split duplicate findings by discarding duplicates or reassigning the entire source group before locking a corpus version. Require at least three independent held-out groups per equipment class for publication claims. The current expansion queue does not meet those gates.

```powershell
& $python -m evaluation.phase10_cvat --assemble "$root/cvat-review" "$root/frames-reviewed"
& $python -m fitvision.equipment convert "$root/frames-reviewed" "$root/coco-equipment" "$root/yolo"
& $python -m fitvision.equipment audit "$root/yolo" "$root/audit" --previews 30
```

After both annotators sign off, write `review.json` with the manifest SHA-256, stats SHA-256, `approved: true` and substantive `review_notes` covering rights, labels, duplicate disposition and coverage. The existing grader requires both classes in all splits. Use a reserved calibration population distinct from train, validation and test. It has the same manifest and images/labels layout as the validation folder and only contains records marked `val` for the evaluator.

```powershell
& $python -m fitvision.equipment stage-training "$root/yolo" "$root/audit/stats.json" "$root/review.json" "$root/training-package"
git archive --format=zip --output="$root/fitvision-equipment-source.zip" HEAD
```

Use the reproducible [Kaggle matrix](../notebooks/fitvision_phase10_equipment_kaggle.ipynb). Upload the new private `training-package/` and `fitvision-equipment-source.zip` as siblings. Attach the private input. Set Accelerator to GPU and enable Internet for dependency and pinned weight downloads. Run all cells. Retrieve `validation-ranking.json` and the chosen arm's `experiment.json` and `fit/equipment.onnx` from `/kaggle/working/fitvision-phase10-equipment-run`. The notebook runs resolution, architecture, class sampling, mosaic scale, learning-rate floor and hard-negative variants. All arms start from named Apache-2.0 checkpoints. The ranking requires positive validation AP and passing parity. Choose the run before using calibration to pick an operating threshold. Use the input size recorded in the run's export report. The example below shows 416 px.

```powershell
$chosen = "$root/kaggle-run/nano-416"
& $python -m evaluation.phase10_detector freeze "$root/yolo" "$root/calibration-only" "$chosen/fit/equipment.onnx" "$root/lock" --size 416 --validation "$chosen/experiment.json"
& $python -m evaluation.phase10_detector test "$root/yolo" "$chosen/fit/equipment.onnx" "$root/lock" "$root/final-detector" --validation "$chosen/experiment.json"
```

Keep test files and independent calibration local. Use grouped paired comparisons against frozen baselines and inspect misses and false positives after opening the sealed test. New threshold or architecture choices require a new sealed group. Preserve reviewer identity records and media in access-controlled storage.

## Phase and viewpoint labels

```powershell
& $python -m evaluation.phase10_phases "$root/phase-readiness.json" --review-template "$root/phase-review.csv"
```

For phases, record half-open local millisecond spans and annotate consecutive eccentric, concentric, transition, pause and rest intervals based on the exercise's visible direction and state. Explicitly label `unknown` where motion evidence is insufficient. Leave unreviewed gaps blank. Dense model training treats these differently. For viewpoint, choose the target's torso and label front, side, oblique or unknown; include ambiguous, rear-facing, cropped and rotating examples and document whether front/rear are collapsed. Use CVAT frame tags or the supplied CSV. Keep camera views of the same person/session together by subject and source. Ask a second rater to adjudicate, report agreement, and preserve rough uncertainty windows for boundary scoring. The causal GRU/TCN interfaces accept timestamp-aligned feature windows with missing masks and stop on incomplete required class support. Compare their boundary delay separately from offline DTW on a newly sealed cohort. [Phase 9 baselines](PHASE9.md)

For tracking, annotate visible anonymous person boxes in consecutive frames with persistent run-local IDs, including partial occlusion and exits. Report ignored regions and ordered events explicitly. One published DVIDS example uses sparse visible boxes and does not support conclusions about long occlusion. [Anonymous reference](../evaluation/results/phase10_tracking_reference.json)

# Phase 11 detector training diagnosis

## Finding

The Phase 10 exports produced **zero class-correct validation matches at IoU 0.50**, including when the score floor was lowered to 0.001. Phase 10 Nano's highest same-class IoU was 0.072 for its best checkpoint and had no usable proposals at the floor in the last checkpoint. Tiny reached 0.038 with best and 0.438 with last. Changing the operating confidence alone could only add incorrect boxes on this validation cohort. [Paired output audit](../evaluation/results/phase11_detector_paired.json)

The learning-rate schedule contributed to both failures. The Phase 10 eight-epoch recipe derived one warm-up epoch, which already used the configured 0.0025 rate in the first recorded epoch. Changing only the warm-up to three epochs with the same staged corpus, architecture-specific initialization, seed, batch, resolution, augmentation and early stopping recovered **0.424 mAP@50 and 0.100 mAP@50:95** for Nano and **0.433 mAP@50 and 0.200 mAP@50:95** for Tiny on historical validation. Nano trainer validation peaked at epoch two and dropped to zero when the recorded rate reached 0.0025 at epoch three. Tiny trainer validation also declined after the early selected checkpoint. This isolates the warm-up as a contributor for this seed and pilot. Independent confirmation with new data is still needed. [Nano learning curve](../evaluation/results/phase11_detector_warmup.json) · [Tiny learning curve](../evaluation/results/phase11_detector_tiny_warmup.json)

## Controls

| 320 px export | mAP@50 | mAP@50:95 | Matches at score 0.15 |
| --- | ---: | ---: | ---: |
| Earlier V2 Nano | 0.407 | 0.135 | 5/22 |
| Phase 10 Nano best | 0.000 | 0.000 | 0/22 |
| Phase 10 Nano last | 0.000 | 0.000 | 0/22 |
| Phase 10 Tiny best | 0.000 | 0.000 | 0/22 |
| Phase 10 Tiny last | 0.000 | 0.000 | 0/22 |
| Nano three-epoch warm-up | 0.424 | 0.100 | 8/22 |
| Tiny three-epoch warm-up | 0.433 | 0.200 | 11/22 |

The shared evaluator uses the 11 reviewed validation frames, 22 original boxes, 320 px BGR top-left letterbox, ONNX Runtime CPU with two threads, score floor 0.001, operating confidence 0.15, class-aware NMS at 0.45 and COCO AP. No historical test artifacts enter this analysis. The paired comparison preserves the old checkpoint's advantage at stricter IoU thresholds. It does not establish independent improvement.

- **Labels.** Read the manifest and checked the staged originals and labels against their digests. Compared all 40 training and 22 validation boxes to the reviewed original COCO XYWH and class names. Maximum XYXY error was 1.14e-13 pixels. Train contained seven confirmed negatives from the original pilot.
- **Geometry and augmentation.** Serving input is a 320 px top-left padded BGR tensor with bilinear resize and inverse ratio. The decoded export carries center XYWH, objectness and two class probabilities. Matching reverses ratio and clamps to the original frame. The schedule comparison preserved Phase 10 flip, HSV and mosaic configuration on both arms. The memorization probe disabled mosaic, mixup, HSV and flip.
- **Checkpoint and losses.** Compared both best graph exports and newly exported last checkpoints. The Phase 10 loss decreased during the five recorded epochs for both variants while validation AP remained zero. Earlier V2 learned under lower starting rates and selected epoch two. The same serving decoder and evaluator yielded measurable V2 AP, and the same Phase 10 Nano initialization plus a changed warm-up produced usable validation boxes.
- **Memorization.** Started from the same pinned Nano initialization with a reduced, augmentation-free optimization setup. Deliberately trained and scored on the same four large, reviewed equipment frames with six boxes. At the evaluated export, mAP@50 was **0.845**, mAP@50:95 **0.749**, and 5/6 boxes matched at the 0.15 operating point. The train/evaluation overlap is intentional and the result checks pipeline wiring. [Full memorization curve and evidence](../evaluation/results/phase11_detector_overfit.json)

Training ran on the local CPU. Both warm-up exports passed the Phase 10 raw PyTorch–ONNX parity gate on ten validation images. Nano's maximum box error was 0.0337 px and Tiny's was 0.00095 px. Detector p95 was 19.89 ms for Nano and 63.20 ms for Tiny in the recorded validation runs. Both candidates require new, independently grouped validation and sealed test data with small and occluded boxes before promotion. The deployment and training defaults remain in place.

## Reproduce

Use the existing isolated LibreYOLO 1.6.0, CPU PyTorch 2.9.1 and torchvision 0.24.1, ONNX Runtime 1.23.2 and pycocotools 2.0.11 research environment. Prepare the historical stages and the exact pinned weights as in [Phase 10](PHASE10_DATASETS.md#equipment-review). Run with fresh output directories.

```powershell
$python = ".\.venv-v2-clean\Scripts\python.exe"
$env:PYTHONPATH = "$env:TEMP/fitvision-phase7-libreyolo;$env:TEMP/fitvision-phase7-deps"
$data = "artifacts/real-validation/training-package"
$weights = "$env:TEMP/fitvision-phase7-weights/LibreYOLOXn.pt"
& $python -m evaluation.phase11_detector_diagnostics paired $data artifacts/phase11/paired-replay --coco artifacts/real-validation/equipment-pilot-reviewed/coco --model v2=artifacts/real-validation/real-yolox-nano/equipment.onnx --model nano-best=artifacts/phase10/nano-historical/fit/equipment.onnx --model nano-last=artifacts/phase10/nano-historical/fit/training/weights/last.pt --model tiny-best=artifacts/phase10/tiny-historical/fit/equipment.onnx --model tiny-last=artifacts/phase10/tiny-historical/fit/training/weights/last.pt
& $python -m evaluation.phase11_detector_diagnostics overfit $data artifacts/phase11/overfit-replay --weights $weights
& $python -m evaluation.phase11_detector_diagnostics schedule $data artifacts/phase11/warmup-replay --weights $weights --warmup 3
& $python -m evaluation.phase11_detector_diagnostics schedule $data artifacts/phase11/tiny-warmup-replay --weights artifacts/phase10/LibreYOLOXt.pt --warmup 3 --architecture tiny
```

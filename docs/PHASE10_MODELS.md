# Phase 10 experimental model cards

## Exercise classifiers

Pose-only supervised research arms use grouped exercise windows and train-only scaling. Logistic and LightGBM consume mask-aware signatures. The GRU, causal TCN and endpoint Transformer consume the past window with missing masks. The spatial-temporal graph uses anatomical adjacency over 12 shoulder-to-ankle nodes and then temporal pooling. The independent cohort is small, contains no fresh shoulder press, and represents public demonstration footage. Training distributions are dominated by MM-Fit. Quantities refer to exercise windows, not repetitions or workout sessions. No experimental classifier is used by the app. [Learning curves, calibration and ONNX](../evaluation/results/phase10_recognition_training.json)

The exported inputs are normalized encoded windows. The matching fitted scaler and feature layout are required in deployment. The ONNX outputs are uncalibrated probabilities. Apply the registered temperature and coverage policy separately. The native LightGBM arm retains its own checkpoint. The Torch GRU/TCN weights remain research-only artifacts. Use the registered holdout and new data for selection claims.

## YOLOX

LibreYOLO 1.6.0 wraps the Apache-2.0 YOLOX Nano and Tiny models. The training matrix pins the upstream weight revision and SHA-256 for both and exports a two-class FP32 ONNX model after training. Consult upstream license and notice files before distribution. The short historical CPU checks produced zero validation AP. The Nano control exceeded the raw box parity limit. No new detector superseded the V2 research checkpoint. [Nano weights](https://huggingface.co/LibreYOLO/LibreYOLOXn) · [Tiny weights](https://huggingface.co/LibreYOLO/LibreYOLOXt) · [GPU matrix](PHASE10_DATASETS.md#equipment-review)

## Pretrained segmentation and pose

The mask study evaluated MediaPipe landscape, general square and multiclass models with CPU Tasks. No model was trained for segmentation. The model path and SHA-256 checks are part of [the evaluator](../evaluation/phase10_masks.py). Download the models from the provider to the declared local paths. The cross-model pose evaluation uses the already documented MediaPipe Lite and MoveNet Lightning assets. COCO sports photos often contain multiple people. Configure the intended pose output count when comparing models in a different deployment. [MediaPipe Image Segmenter model documentation](https://developers.google.com/edge/mediapipe/solutions/vision/image_segmenter) · [Phase 8 pose setup](PHASE8.md)

```powershell
New-Item -ItemType Directory -Force models,artifacts/phase10 | Out-Null
curl.exe -fL "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter_landscape/float16/1/selfie_segmenter_landscape.tflite" -o models/selfie_segmenter_landscape.tflite
curl.exe -fL "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter/float16/1/selfie_segmenter.tflite" -o artifacts/phase10/selfie-general.tflite
curl.exe -fL "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/1/selfie_multiclass_256x256.tflite" -o artifacts/phase10/selfie-multiclass.tflite
```

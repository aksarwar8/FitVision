# FitVision resume material

## Project description

CPU-based computer vision pipeline and Streamlit dashboard for single-person workout analysis. FitVision measures bilateral joint motion, counts repetitions, and compares manual exercise selection with experimental automatic routing.

## Three-bullet resume version

- Built a Python, OpenCV, and MediaPipe application that analyzes prerecorded video and CLI webcam streams, derives bilateral joint angles and angular velocity, and exports session and repetition data.
- Implemented fixed and adaptive repetition counters for squats, curls, and presses. On five fresh annotated clips, fixed mode achieved 0.20 reps per clip count MAE, while adaptive mode increased strict event F1 from 0.588 to 0.800.
- Compared logistic regression, GRU, and temporal CNN on a subject-disjoint MM-Fit pilot. Logistic regression achieved 0.918 macro F1 on the three-subject, single-view test split.

## Four-bullet technical resume version

- Integrated CPU BlazePose GHUM Lite with timestamped OpenCV capture, quality-gated 2D geometry, elapsed-time EMA smoothing, and bilateral angular velocity.
- Built hysteresis and endpoint-hold counting alongside a rest-calibrated cycle detector with continuity-checked side handoffs and separate range confirmation.
- Prepared 539 causal windows from 49 MM-Fit excerpts with group and exact-copy leakage checks, training-only scaling, and observation masks. Held-out macro F1 was 0.918 for logistic regression, 0.738 for GRU, and 0.417 for temporal CNN.
- Shipped a local Streamlit dashboard with annotated H.264 playback, interactive joint charts, and CSV/JSON downloads. Measured 29.53 full backend FPS for manual fixed mode on a 70-frame squat excerpt across three CPU runs, including video encoding and report generation.

## 60-second explanation

I built FitVision to measure exercise from ordinary video on a CPU. OpenCV handles video and webcam capture, and MediaPipe supplies landmarks. I convert those landmarks to image-space joint angles, filter low-quality observations, and use the timestamps to smooth trajectories and estimate angular velocity. I compared a threshold-based counter with an adaptive detector that looks for rest, onset, reversal, and return. The fixed counter had lower count error on five fresh clips, while adaptive mode aligned better with hand-labeled movement times. I also tested three classifiers on subject-disjoint MM-Fit data. Logistic regression led in the small single-view test and then misclassified a separate squat clip. The dashboard makes those results inspectable with overlays, charts, per-rep measurements, and downloads.

## Detailed technical explanation

FitVision uses one shared frame pipeline for the CLI and app. MediaPipe runs in VIDEO mode with fresh tracking state per video or camera stream. Visibility, optional presence, image bounds, and vector validity determine which of ten bilateral joint angles can be measured. A causal EMA smooths each projected angle and a backward difference estimates signed velocity. Long gaps reset feature and counter state.

The fixed counter requires ordered endpoints, hysteresis, a held return, and minimum duration, range, and coverage. The adaptive detector learns rest, confirms motion and reversal, and times the completed return. It keeps movement completion and preset range attainment separate. Both preserve missing observations, and the release keeps fixed as the default.

Recognition constructs timestamped windows of angles, velocities, and normalized landmark coordinates with observation masks. Model preparation enforces subject and source separation, and streaming predictions add coverage and confidence gates, a probability smoother, and a route hold. A route change waits for an open repetition attempt to finish or reset. The best offline classifier achieved 0.918 test macro F1 on one MM-Fit view, while the external squat failure shows the need for cross-source validation. The app encodes annotated frames to H.264 and exposes counts, coverage, timing, range, and asymmetry for review.

[Methods and historical results](../WORKLOG.md) · [Release benchmark](../README.md#application-performance)

## Verified V2 addition

- Extended FitVision with source-grouped YOLOX data preparation, CPU ONNX deployment, and a Kaggle fine-tuning workflow. Verified OpenCV and ONNX Runtime compatibility with fixture weights and preserved the V1 pose and repetition exports byte for byte on a real workout clip.
- Implemented greedy IoU, Kalman/Hungarian and two-pass equipment tracking. On the same 48-frame synthetic sequence the two-pass tracker reached 0.870 HOTA and 0.979 IDF1. Built wrist association and measured both successful assignments and missing-torso abstentions on sparse manually annotated footage.
- Integrated pretrained human segmentation, per-rep tempo and coverage-aware movement metrics into Streamlit. Measured 26.77 full analysis FPS for pose plus segmentation on a 70-frame Windows CPU benchmark. Built a group-disjoint multimodal recognition experiment for a future paired-data ablation. [Verified scope and metrics](V2.md)

## Real-world V2 release description

Built a CPU-first workout video analysis system with MediaPipe pose, OpenCV capture, repetition analytics and a Streamlit interface. Curated a provenance-tracked, source-group-disjoint equipment pilot of 70 real images and 86 boxes, fine-tuned YOLOX-Nano, exported to ONNX, and validated runtime parity against PyTorch. Measured external recognition, real-video tracking and pretrained segmentation, then used held-out errors to keep equipment-assisted analysis experimental. Verified byte-identical V1 exports on a real regression clip. [Reproducible results](REAL_VALIDATION.md)

## Phase 8 project description

Extended FitVision with opt-in movement-phase timelines, confidence-gated form cues, interpretable repetition scoring, estimated 3D trajectories and anonymous person tracking. Benchmarked MediaPipe and MoveNet on 1,476 real frames per backend and evaluated phase timing, exercise segmentation and tracking against manually reviewed references. Preserved the default MediaPipe workflow after MoveNet traded higher throughput for lower measurement coverage and higher repetition-count error. Verified legacy exports byte for byte. [Phase 8 evidence](PHASE8.md)

## Phase 10 resume description

Built a CPU-first workout analysis system with MediaPipe pose, OpenCV, Streamlit, and source-grouped evaluation. Developed a provenance-tracked CVAT and Kaggle workflow for two-class YOLOX training, trained and compared six pose-based exercise classifiers, and verified ONNX parity on three exports. Benchmarked models on fresh workout sources and 18 individually licensed sports photos, identified generalization and unsupported-exercise failures, and verified byte-identical legacy analytics exports. [Measured scope](PHASE10.md)

## Phase 11 resume description

Productionized a CPU-first computer vision workout analyzer with FastAPI, isolated asynchronous video jobs, Streamlit integration, Docker Compose and Prometheus/Grafana observability. Benchmarked 20 real-video jobs across standalone and API modes, verified byte-identical regression exports, and isolated a YOLOX warm-up regression using paired validation and a controlled memorization test. [Measured scope](PHASE11.md)

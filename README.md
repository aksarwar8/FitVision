# FitVision

FitVision turns a workout video or webcam stream into a pose overlay, repetition count, and joint-motion report. I built it to study how far a CPU-only pose pipeline can go in measuring exercise, and where missing landmarks, camera angle, and timing make those measurements unreliable.

![FitVision dashboard showing an analyzed squat clip, session metrics, and bilateral joint charts](docs/workout-overview.jpg)

## What it does

- Analyze recorded video in Streamlit or use the CLI with a recording or webcam.
- Track one person with MediaPipe BlazePose GHUM Lite and measure five bilateral joints.
- Count squats, bicep curls, and shoulder presses with a fixed counter or an experimental adaptive cycle detector.
- Opt into automatic exercise recognition with a locally trained checkpoint.
- Review annotated playback, angle and velocity charts, range of motion, asymmetry, and measurement coverage. Export landmarks, joint features, repetitions, and session metrics.

[Two-minute demo](docs/DEMO.md) · [Architecture](ARCHITECTURE.md) · [Evaluation and reproduction](WORKLOG.md) · [Interview notes](docs/INTERVIEW.md) · [Resume summary](docs/RESUME.md)

## Architecture

```mermaid
flowchart LR
    A["Recorded video or CLI webcam"] --> B["OpenCV decode and timestamps"]
    B --> C["MediaPipe CPU pose"]
    C --> D["Quality gates and temporal joint features"]
    D --> E["Manual exercise selection"]
    D --> F["Causal window classifier"]
    F --> G["Abstention and exercise routing"]
    E --> H["Fixed or adaptive counter"]
    G --> H
    C --> I["Skeleton overlay"]
    D --> I
    H --> I
    H --> J["Repetition and session reports"]
    D --> K["Angle and velocity charts"]
    I --> L["CLI preview or Streamlit playback"]
    J --> M["CSV and JSON downloads"]
    D --> M
```

Python 3.11, OpenCV, MediaPipe Tasks, and NumPy implement the video pipeline. Scikit-learn fits logistic regression and PyTorch trains the GRU and temporal CNN. Streamlit, Altair, pandas, and FFmpeg provide the dashboard and browser video. Matplotlib generates offline angle plots, and pytest covers geometry, timing, counters, recognition, exports, and app behavior.

## Windows setup

Use 64-bit CPython 3.11. Clone FitVision in PowerShell, then run the setup from the repository root. If you already have a checkout, start with the virtual environment command.

```powershell
git clone https://github.com/aksarwar8/FitVision.git FitVision
cd FitVision
py -3.11 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install -r requirements-windows.txt
& $python -m pip install -r requirements-app-windows.txt
& $python -m pip install --no-build-isolation --no-deps -e .
& $python -m pip check
```

Use a single OpenCV distribution. For the complete test suite and optional classifier, install the Windows CPU recognition dependencies before running pytest.

```powershell
& $python -m pip install -r requirements-recognition-windows.txt
& $python -m pip check
& $python -m pytest -q -r s
```

## Model

Download the versioned Google Pose Landmarker Lite bundle once.

```powershell
New-Item -ItemType Directory -Force models | Out-Null
curl.exe -fLsS -o models/pose_landmarker_lite.task https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task
Get-FileHash models/pose_landmarker_lite.task -Algorithm SHA256
```

Expected SHA-256 is `59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a`. The model card lists Apache License 2.0. [Pose Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker) · [BlazePose model card](https://storage.googleapis.com/mediapipe-assets/Model%20Card%20BlazePose%20GHUM%203D.pdf#page=2)

## Workout analytics app

```powershell
& $python -m streamlit run streamlit_app.py
```

Open `http://127.0.0.1:8501`, upload the [demo squat](docs/DEMO.md), choose **Squat** and **Fixed**, and select **Analyze video**. Play or seek the processed video and select **Hip** or **Knee** to inspect the left and right traces. The session overview and repetition table show durations, observed range of motion, asymmetry, and measurement coverage. Download the session, repetitions, and joint features as CSV or download the JSON report for the session, events, predictions, and processing metadata.

<details>
<summary>Repetition table and report downloads</summary>

![Streamlit repetition table with four squat events and report download controls](docs/workout-reports.jpg)

</details>

The screenshots show an actual analysis of the seven-second MM-Fit `w00-00.avi` excerpt with FitVision overlays. The fixed counter emitted four events over 70 frames with 100% primary-angle coverage. MM-Fit video by David Strömbäck, Sangxia Huang, and Valentin Radu, licensed CC BY 4.0. FitVision shortened and downsampled the source and added overlays. [Source dataset](https://zenodo.org/records/7672767) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

The bundled Streamlit configuration binds to loopback. The uploaded and annotated videos stay in the local session, and temporary processing files are removed after analysis. **Clear session** removes the upload and results from the dashboard.

## CLI

Download the sample into `artifacts/squat.webm` using [DEMO.md](docs/DEMO.md#prepare-before-the-demo). Each export needs an unused filename in an existing directory.

```powershell
& $python -m fitvision --video artifacts/squat.webm --exercise squat --overlay-angles
& $python -m fitvision --camera 0 --exercise squat --overlay-angles
& $python -m fitvision --video artifacts/squat.webm --exercise squat --no-display --landmarks-out artifacts/landmarks.jsonl --features-out artifacts/features.csv --reps-out artifacts/reps.json --summary-out artifacts/session.csv
& $python -m fitvision --video artifacts/squat.webm --exercise squat --counter adaptive --no-display --reps-out artifacts/adaptive.json
& $python -m fitvision plot artifacts/features.csv --joints hip knee --output artifacts/angles.png
```

Select **Q**, **Esc**, or close the preview to stop. Use **Ctrl+C** in headless mode or set `--max-frames` for a bounded run. In the CLI, `--model` selects the pose bundle. Streamlit accepts `FITVISION_POSE_MODEL`. [Options and schemas](ARCHITECTURE.md)

## Movement measurement

Normalized landmark coordinates become aspect-correct image pixels through `(x × width, y × height)`. For landmarks A–B–C, normalize the vectors from B to A and B to C, then compute the unsigned angle using `atan2(sine magnitude, dot product)` in degrees. The feature extractor rejects out-of-frame, degenerate, or low-quality triplets. It smooths each joint causally with `α = 1 − exp(−Δt/τ)`, using `τ = 150 ms` by default. Backward differences on the smoothed angles give signed degrees per second. Gaps over 250 ms reset feature history by default. Bilateral asymmetry is the absolute difference between paired angles.

| Counter | Evidence required | Practical trade-off |
| --- | --- | --- |
| Fixed (default) | Start endpoint, hysteresis departure, opposite endpoint, and held return. Duration, excursion, and coverage gates apply. | Predictable thresholds. A cropped joint or incomplete endpoint can hide a valid movement. |
| Adaptive (experimental) | Calibrated rest, sustained onset, reversal, and confirmed return near rest. Range targets are reported separately. | Can count shallower cycles and report earlier movement boundaries. Requires enough rest to calibrate and confirm, so short clips or fast transitions can lose events. |

The 2D angles depend on camera viewpoint and framing. Ground-truth comparison used hand-marked pixel centers, with six angle measurements on three frames of one clip. The observed mean absolute disagreement was 6.13°. The separate repetition evaluation used one-to-one chronological matching with a 700 ms tolerance at both boundaries. On the five fresh clips, fixed versus adaptive count MAE was 0.20 versus 0.60 reps per clip, and strict event F1 was 0.588 versus 0.800. This is a count-versus-timing trade-off on that sample. [Paired results](evaluation/results/phase31_comparison.json) · [Evaluation protocol](WORKLOG.md)

## Automatic exercise recognition

The classifier uses a causal window of 20 samples at 100 ms spacing with a 500 ms hop. Each frame contributes 44 measurements covering smoothed angles, angular velocities, and hip-centered, torso-scaled landmark coordinates. Training-derived scaling and observation masks preserve missing data. A coverage gate, confidence threshold, probability smoothing, and label persistence govern the live route. An active count attempt owns its route until it completes or resets.

Install the recognition dependencies, then prepare and train the checkpoint from the MM-Fit excerpts.

```powershell
& $python evaluation/mmfit.py --plan-only
& $python evaluation/mmfit.py
& $python -m fitvision recognition inspect artifacts/phase4/mmfit/manifest.csv
& $python -m fitvision recognition prepare artifacts/phase4/mmfit/manifest.csv artifacts/phase4/mmfit-windows.npz
& $python -m fitvision recognition train artifacts/phase4/mmfit-windows.npz artifacts/phase4/models
& $python -m fitvision --video artifacts/phase4/mmfit/clips/w00-00.avi --no-display --auto-model artifacts/phase4/models/gru.pt --recognition-out artifacts/auto-predictions.jsonl --summary-out artifacts/auto-session.json
```

Streamlit defaults to the local logistic checkpoint in that model directory when you choose **Automatic recognition**. Set `$env:FITVISION_RECOGNITION_MODEL = "artifacts/phase4/models/gru.pt"` before launching to reproduce the GRU demo. Use new output paths for repeat runs. [Manifest and leakage rules](ARCHITECTURE.md#temporal-exercise-recognition) · [Training and streaming checks](WORKLOG.md)

### Held-out pilot results

MM-Fit supplied 49 seven-second excerpts from 10 participants. Training, validation, and test had five, two, and three subjects respectively. The single-view test had 154 overlapping windows across four classes. Subjects, original recordings, and exact-file matches could not cross splits. Validation selected temporal checkpoints and the test was scored independently.

| Classifier | Representation | Test accuracy | Macro F1 | Forced F1 | Accepted | CPU median / p95 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Logistic regression | Mask-aware window statistics | 88.3% | 0.918 | 0.917 | 148/154 | 0.272 / 0.537 ms |
| GRU | Last recurrent hidden state | 55.2% | 0.738 | 0.833 | 85/154 | 2.378 / 3.771 ms |
| Temporal CNN | Dilated convolutions, mean/max pooling | 30.5% | 0.417 | 0.813 | 47/154 | 1.161 / 2.426 ms |

Abstentions count as misses. Forced F1 uses the top class for every window without coverage or confidence gating. The neural models abstained more often, which accounts for part of the gap. Logistic regression still led on forced F1. Its aggregate statistics may capture enough of the exercise signal for this small pilot, but the study did not isolate the effects of sample size, calibration, model capacity, or temporal-order information. Latencies are historical batch-one classifier measurements, excluding video, pose, routing, rendering, and export. [Original pilot](evaluation/results/phase4_pilot.json) · [Historical verification](evaluation/results/phase4_verification.json)

## Application performance

On an Intel Core i5-1155G7 (Windows x64, CPU only), the release benchmark processed the same 70-frame MM-Fit squat excerpt three times per mode with rotated run order. The values are medians of three runs. Stage latency uses the mean per call from each run.

| Mode | Pose (ms/frame) | Features (ms/frame) | Counter (ms/update) | GRU (ms/window) | Frame-loop FPS | Full analysis FPS | Events |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Manual fixed | 19.73 | 0.396 | 0.062 | — | 42.05 | 29.53 | 4 |
| Manual adaptive | 26.59 | 0.563 | 0.142 | — | 30.44 | 25.96 | 1 |
| Automatic GRU and fixed | 20.68 | 0.426 | 0.067 | 1.493 | 39.59 | 33.02 | 2 |

Full analysis FPS includes backend setup, decoding, pose, features, counting, H.264 encoding, report serialization, and temporary-file cleanup. It excludes browser upload transport and rendering. The GRU row made 11 predictions per run and updated a counter on 40 of 70 frames after routing. The manual fixed trials ranged from 13.85 to 34.85 full analysis FPS, so the timings cannot establish a speed ordering between modes.

The clean Windows environment passed **95 tests** with zero skips and no dependency conflicts. [Trial data](evaluation/results/phase6_application.json) · [Benchmark command and verification](WORKLOG.md#phase-6--portfolio-release-verification)

## V2 · Phase 7 equipment detection

The optional equipment package separates two-class YOLOX-Nano inference from the pose pipeline. The pilot trained on rights-checked workout images with source-group splits and exported to ONNX. Across 22 held-out images it achieved 0.088 mAP@50 and missed all 12 dumbbells at the validation-selected threshold. Equipment inference remains experimental. The standalone CLI accepts a local recording or webcam. [Real-data results and reproduction](docs/REAL_VALIDATION.md) · [Kaggle notebook](notebooks/fitvision_equipment_kaggle.ipynb)

## V2 · Optional movement and foreground analytics

The local dashboard can show a pretrained human foreground mask and report repetition tempo and consistency. With a local equipment ONNX checkpoint, it also shows equipment IDs, wrist association, image-plane trajectories and observed equipment evidence. The pose-only fixed counter remains the default. Real-data evaluation covers tracking, sparse oracle-box association, external recognition, foreground masks and trained-model CPU throughput. [Real-world validation](docs/REAL_VALIDATION.md) · [Historical V2 infrastructure report](docs/V2.md)

## Phase 8 · Experimental movement coaching

The optional movement panel shows exercise intervals, phase and viewpoint estimates, repetition score components, confidence-gated observations, and body-relative 3D trajectories. Anonymous person tracks have independent movement reports. The Windows benchmark found that MoveNet was faster but returned fewer usable measurements and higher repetition count error. Viewpoint, phase and automatic segmentation also showed substantial limitations on independent footage. The default MediaPipe and manual fixed-count workflow remains available. [Phase 8 results and setup](docs/PHASE8.md) · [Dashboard demo](docs/DEMO.md)

## Phase 9 · Accuracy and robustness research

The Phase 9 study compares pose filters and cropping, exercise-recognition ablations, temporal decoding, viewpoint estimation, equipment tiling, and person recovery. It includes fresh independent recognition footage, paired synthetic corruption curves, failure reports, and explicit promotion criteria. The current app retains its existing defaults. [Phase 9 evaluation and reproduction](docs/PHASE9.md)

## Phase 10 · Datasets, training and validation

Phase 10 compares six trained exercise models on fresh source-held-out footage, benchmarks pose and segmentation on individually licensed COCO sports photos, and adds a reviewed detector training workflow with isolated validation, calibration and test roles. The fresh data exposed unsupported-exercise errors and regressions in estimated 3D viewpoint. Candidate equipment boxes await human review. [Results and reproduction](docs/PHASE10.md) · [Dataset cards and CVAT/Kaggle handoff](docs/PHASE10_DATASETS.md) · [Model cards](docs/PHASE10_MODELS.md)

## Phase 11 · Local API and production diagnostics

The optional FastAPI service accepts recorded videos, runs bounded background jobs, and serves annotated MP4, CSV and structured reports. Streamlit can submit jobs to the API while retaining standalone operation. CPU Compose targets include optional Prometheus and Grafana. The controlled detector diagnosis recovered historical validation AP for Nano and Tiny by lengthening warm-up. Both candidates remain experimental. [Deployment](docs/PHASE11_DEPLOYMENT.md) · [API and OpenAPI](docs/PHASE11_API.md) · [Measured comparisons](docs/PHASE11.md)

## Limitations and future work

- The pilot covers three held-out people recorded from one camera view. Window-level scores cannot establish cross-view generalization or end-to-end exercise switching accuracy. On the external FitnessScape squat, logistic regression routed to `idle-other` and counted zero despite accepting all 11 windows.
- Cropping and occlusion reduce usable measurements. The development squat provided no valid right-ankle angles, and both counters missed the cropped diagnostic curls at 59.8% primary-angle coverage.
- The app handles one person, clips up to 75 MB, under three minutes, and at most 6,000 frames. Playback is silent H.264 at the source's reported FPS. Variable-frame-rate clips can drift relative to the charts.
- Future evaluation can add subject-disjoint camera views and sources, independently annotated movement boundaries, and classification calibration and switching-delay measurements. [Roadmap](ROADMAP.md)

## Data and model acknowledgments

- MM-Fit by David Strömbäck, Sangxia Huang, and Valentin Radu supplies recognition footage and the screenshot excerpt. [RGB release and CC BY 4.0 terms](https://zenodo.org/records/7672767)
- The public squat demo is by FitnessScape under CC BY 3.0. The count evaluations also used credited CDC, Colossus Fitness, and Danielflefil sources. [Squat source](https://commons.wikimedia.org/wiki/File:Squat_-_exercise_demonstration_video.webm) · [Evaluation sources and licenses](WORKLOG.md)
- MediaPipe BlazePose GHUM Lite is Google's Apache-2.0 model. Media and weights are downloaded or generated locally. The repository includes release screenshots and small evaluation reports. [Model card](https://storage.googleapis.com/mediapipe-assets/Model%20Card%20BlazePose%20GHUM%203D.pdf#page=2)

## License

FitVision's original source code is available under the [MIT License](LICENSE). Third-party materials retain their respective licenses and attributions above.

# FitVision worklog

## V2 real-world validation candidate

- Reviewed public equipment sources and manually annotated a 70-image, 86-box pilot covering 10 groups. Trained YOLOX-Nano on CPU, exported ONNX and froze confidence and NMS on validation. Held-out test mAP@50 was 0.088, and all 12 test dumbbells were missed at the chosen setting.
- Compared three trackers on real sparse identity labels, tested cropped wrist association with supplied boxes, scored frozen pose recognition on four external source groups, and measured pretrained person masks on 16 rights-checked COCO images. The trained detector created false associations on a known negative, and the optional cropped fallback abstained throughout the separate bench diagnostic.
- Replayed the complete pipeline on real squat and curl footage, captured the running dashboard on real video, and verified byte-identical V1 exports. The manual fixed counter remains the default. [Measurements, failure cases and reproduction](docs/REAL_VALIDATION.md)

## 2026-12-10 · Phase 1

- Started from an empty Git repository. Selected 64-bit CPython 3.11.9 from the installed Python versions and created `.venv` with `py -3.11 -m venv .venv`.
- Installed MediaPipe 0.10.32, OpenCV Contrib 4.12.0.88, NumPy 2.2.6, and pytest 8.4.2. Recorded the resolved Windows environment in `requirements-windows.txt`. Editable install and `pip check` succeeded.
- Implemented synchronous capture, pose estimation, visibility-aware rendering, timing, and optional timestamped JSONL export. Added 21 unit tests for timestamps, capture failures and retries, landmark mapping, rendering, and processing metrics.
- Downloaded Google's version 1 BlazePose Lite model to the ignored `models/` directory. MediaPipe reported the TensorFlow Lite XNNPACK delegate for CPU.

## Reproduce the recorded-video runs

Use the installation and model commands in [README.md](README.md). The benchmark clip is *Squat - exercise demonstration video* by FitnessScape, CC BY 3.0. The downloaded file was used as supplied, at 1280×720 and a nominal 30 FPS. SHA-256 is `2440985661c3533a4ce78472b0f4577dbdf023aff3f8f9a225bbb5ff8071b1e9`. [Source and attribution](https://commons.wikimedia.org/wiki/File:Squat_-_exercise_demonstration_video.webm) · [CC BY 3.0 license](https://creativecommons.org/licenses/by/3.0/)

```powershell
New-Item -ItemType Directory -Force artifacts | Out-Null
curl.exe -fLsS -A 'FitVision/0.1 (local reproducibility benchmark)' -o artifacts/squat.webm https://upload.wikimedia.org/wikipedia/commons/5/5c/Squat_-_exercise_demonstration_video.webm
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\fitvision.exe --video artifacts/squat.webm --no-display --landmarks-out artifacts/squat-landmarks.jsonl
1..3 | ForEach-Object { .\.venv\Scripts\fitvision.exe --video artifacts/squat.webm --no-display }
.\.venv\Scripts\fitvision.exe --video artifacts/squat.webm --max-frames 10
```

Run the export with an unused filename when repeating it.

## Observed performance

Local Windows 11 x64 laptop with Intel Core i5-1155G7, Python 3.11.9, BlazePose Lite v1, and default thresholds. Each run starts a new process and includes the first frame. The three headless trials rendered the overlay in memory. The export run also serialized landmarks and wrote the JSONL file.

| Run | Frames with pose / processed | Elapsed (s) | Mean inference (ms) | Max inference (ms) | Processing FPS |
| --- | ---: | ---: | ---: | ---: | ---: |
| Headless 1 | 213 / 213 | 9.510 | 38.92 | 73.63 | 22.40 |
| Headless 2 | 213 / 213 | 7.735 | 31.32 | 117.97 | 27.54 |
| Headless 3 | 213 / 213 | 9.246 | 38.37 | 78.09 | 23.04 |
| Headless with JSONL | 213 / 213 | 11.667 | 47.13 | 146.11 | 18.26 |
| Desktop preview smoke test | 10 / 10 | 1.447 | 106.41 | 188.10 | 6.91 |

Median headless processing throughput was **23.04 FPS**. Median of the three per-run mean inference latencies was **38.37 ms**. Timing reflects this machine, input, and session. Pose counts measure model output coverage. Landmark accuracy requires labeled comparisons.

## Other verification

- Parsed all 213 JSONL rows from the squat clip. Each had 33 indexed landmarks with visibility scores in range. Frame timestamps increased strictly from 0 to 7067 ms.
- Ran `.\.venv\Scripts\fitvision.exe --camera 0 --no-display --max-frames 10` on the laptop webcam. It processed 10 frames, detected a pose on eight, and exited successfully. No camera frames or landmarks were saved.
- Ran a six-frame synthetic blank video through the real CPU model. All frames exported empty landmark lists with 40 ms timestamp intervals.
- A missing file, invalid MP4, and missing model each exited with status 1 and an explanatory error. An existing export was protected from overwriting.

## 2026-12-10 · Phase 2

Added 2D joint geometry, quality gates for visibility and optional presence, timestamp-aware smoothing, angular velocity, and bilateral angle differences. The pipeline can export CSV and JSON, display optional angle overlays, and plot the saved trajectories offline. The original landmark JSONL schema is preserved.

### Commands

```powershell
.\.venv\Scripts\python.exe -m pip install --no-build-isolation --no-deps -e .
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\fitvision.exe --video artifacts/squat.webm --no-display --features-out artifacts/squat-features.csv --features-out artifacts/squat-features.json
foreach ($i in (2..3)) {
    .\.venv\Scripts\fitvision.exe --video artifacts/squat.webm --no-display --features-out "artifacts/squat-features-trial-$i.csv"
}
.\.venv\Scripts\fitvision.exe plot artifacts/squat-features.csv --output artifacts/squat-angle-trajectories.png
.\.venv\Scripts\fitvision.exe plot artifacts/squat-features.json --output artifacts/squat-hip-knee.png --joints hip knee
.\.venv\Scripts\fitvision.exe --video artifacts/squat.webm --overlay-angles --max-frames 10
```

Use unused filenames when repeating these commands. The benchmark used the same 1280×720 squat clip and CPU model identified above, with all default Phase 2 thresholds and the 150 ms smoother.

### Runtime and coverage

| Headless run | Frames | Elapsed (s) | Mean pose inference (ms) | Mean feature extraction (ms) | Max feature extraction (ms) | End-to-end FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CSV and JSON | 213 | 5.229 | 20.09 | 0.409 | 1.226 | 40.73 |
| CSV only, trial 2 | 213 | 4.982 | 19.31 | 0.398 | 1.268 | 42.75 |
| CSV only, trial 3 | 213 | 4.997 | 19.28 | 0.396 | 1.100 | 42.63 |

Each run used a fresh process. Extraction timing excludes pose inference and writing. End-to-end FPS includes decode, pose inference, rendering in memory, feature extraction, and the requested export writers. These sessions do not establish a speed difference versus the earlier Phase 1 benchmark.

The dual export contains 213 matched CSV and JSON records, with **1,451 / 2,130 (68.1%)** valid raw angle slots after quality and geometry checks. Each percentage below is relative to 213 frames.

| Joint | Left valid | Right valid |
| --- | ---: | ---: |
| Elbow | 82 (38.5%) | 213 (100%) |
| Shoulder | 208 (97.7%) | 213 (100%) |
| Hip | 202 (94.8%) | 213 (100%) |
| Knee | 202 (94.8%) | 79 (37.1%) |
| Ankle | 39 (18.3%) | 0 (0%) |

The right hip reached smoothed minima of **49.9° at 2.467 s** and **50.7° at 5.533 s**. It returned to **165.2° at 4.200 s** between those periods. The left knee showed a similar flexion and extension pattern. Right knee and both ankle traces were sparse, consistent with the framing and partially obscured lower legs. Gaps in the plots represent missing measurements. The smoothed hip curves lag the raw curves around rapid changes.

### Manual 2D comparison

Marked approximate pixel centers on three decoded frames before opening the Phase 2 outputs. Used the camera-facing right side and selected a standing frame, a low frame, and an intermediate frame. Coordinates below are `A, B, C` in original 1280×720 pixels, with `B` as the joint center. Reference angles were calculated independently as `degrees(atan2(abs(cross2D(A-B, C-B)), dot(A-B, C-B)))` and compared with raw features from the corresponding frame.

| Frame / timestamp | Joint | Hand-marked coordinates | Reference | Model | Absolute difference |
| --- | --- | --- | ---: | ---: | ---: |
| 20 / 667 ms | Right elbow | (557,115), (563,197), (630,100) | 38.82° | 29.97° | 8.84° |
| 20 / 667 ms | Right hip | (557,115), (528,399), (554,544) | 164.00° | 164.24° | 0.24° |
| 65 / 2167 ms | Right elbow | (562,417), (560,494), (652,432) | 54.54° | 47.09° | 7.44° |
| 65 / 2167 ms | Right hip | (562,417), (474,621), (648,563) | 48.23° | 52.13° | 3.90° |
| 185 / 6167 ms | Right elbow | (572,240), (576,322), (651,245) | 47.04° | 61.08° | 14.04° |
| 185 / 6167 ms | Right hip | (572,240), (469,448), (620,552) | 98.21° | 95.93° | 2.29° |

Mean absolute disagreement was **6.13°** across the six comparisons. These hand marks come from one annotator and one oblique clip. Clothing, occlusion, and uncertainty in joint centers affect the comparison. The synthetic angle and distance tests check the geometry independently. Broader pose accuracy and 3D angle accuracy require different reference data.

## 2026-12-10 · Phase 3

Added exercise profiles, a causal repetition state machine, a live overlay, and streaming event exports with end-of-session summaries. The synthetic tests cover cycle order and multiple repetitions, both cycle orientations, partial cycles, threshold noise, endpoint confirmation, irregular timestamps, visibility, bilateral selection, tracking recovery, duration, range, and coverage. The counter adds no model dependency.

### Video sources and annotations

The FitnessScape clip from Phases 1–2 was the squat development clip. The angle trace and sparse knee coverage informed the choice of hip angle and the initial squat thresholds. The curl and press presets were set using elbow motion and synthetic trajectories. The three CDC excerpts were then scored with the frozen defaults and automatic side selection. The evaluation demonstrators differ from the FitnessScape demonstrator. The curl and half-squat excerpts share a CDC demonstrator, so the three evaluation clips are not independent subjects.

| Clip ID | Footage and license | Source video excerpt |
| --- | --- | --- |
| `dev` | FitnessScape, *Squat - exercise demonstration video*, CC BY 3.0. [Source](https://commons.wikimedia.org/wiki/File:Squat_-_exercise_demonstration_video.webm) | Full clip |
| `curl` | CDC, *Muscle Strengthening at Home - Bicep Curls*, U.S. public domain. [Source](https://commons.wikimedia.org/wiki/File:Muscle_Strengthening_at_Home_-_Bicep_Curls.webm) | 34.50–46.20 s |
| `press` | CDC, *Muscle Strengthening at the Gym - Overhead Press*, U.S. public domain. [Source](https://commons.wikimedia.org/wiki/File:Muscle_Strengthening_at_the_Gym_-_Overhead_Press.webm) | 20.80–29.85 s |
| `squat` | CDC, *Muscle Strengthening at Home - Half squat*, U.S. public domain. [Source](https://commons.wikimedia.org/wiki/File:Muscle_Strengthening_at_Home_-_Half_squat.webm) | 17.40–32.40 s |

Viewed source frames at sub-second intervals and marked the approximate departure from and return to the exercise's starting position. The excerpts cover contiguous demonstrations. Cropped transitions in the curl required estimating timing from the visible arm motion. Labels were recorded before running the evaluator and are relative to each excerpt. [Manual boundaries](evaluation/phase3_annotations.csv)

Count error is the absolute difference between predicted and annotated repetition counts. Only the three evaluation clips contribute to count MAE. Event precision and recall use one-to-one chronological matching with both start and end within **700 ms** of a manual annotation. Precision is undefined when a clip has no predicted events.

### Reproduce the runs

Use the setup and development clip commands above. The CDC source files and local MJPEG excerpts stay in the ignored artifacts directory. The excerpts retain their decoded dimensions and nominal frame rates, with audio omitted.

```powershell
New-Item -ItemType Directory -Force artifacts/phase3 | Out-Null
$clipAgent = 'FitVision/0.1 (local reproducibility benchmark)'
curl.exe -fLsS -A $clipAgent -o artifacts/phase3/curl-cdc.webm https://upload.wikimedia.org/wikipedia/commons/4/44/Muscle_Strengthening_at_Home_-_Bicep_Curls.webm
curl.exe -fLsS -A $clipAgent -o artifacts/phase3/press-cdc.webm https://upload.wikimedia.org/wikipedia/commons/c/c9/Muscle_Strengthening_at_the_Gym_-_Overhead_Press.webm
curl.exe -fLsS -A $clipAgent -o artifacts/phase3/squat-cdc.webm https://upload.wikimedia.org/wikipedia/commons/a/ae/Muscle_Strengthening_at_Home_-_Half_squat.webm
.\.venv\Scripts\python.exe evaluation/phase3.py prepare
$phase3Runs = @(
    @{Name='dev'; Exercise='squat'; Video='artifacts/squat.webm'},
    @{Name='curl'; Exercise='bicep-curl'; Video='artifacts/phase3/curl-eval.avi'},
    @{Name='press'; Exercise='shoulder-press'; Video='artifacts/phase3/press-eval.avi'},
    @{Name='squat'; Exercise='squat'; Video='artifacts/phase3/squat-eval.avi'}
)
foreach ($phase3Run in $phase3Runs) {
    $stem = "artifacts/phase3/$($phase3Run.Name)"
    .\.venv\Scripts\fitvision.exe --video $phase3Run.Video --exercise $phase3Run.Exercise --no-display --reps-out "$stem-reps.json" --reps-out "$stem-reps.csv" --summary-out "$stem-summary.json" --summary-out "$stem-summary.csv"
}
.\.venv\Scripts\python.exe evaluation/phase3.py score
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m pip check
```

Use unused output filenames when repeating the runs. The original CDC SHA-256 hashes are `33475133ca9947637f053fcfe60077b63bcc0bf667ae5fe4f33a675665506eff` for curl, `af698f935566d782f5b3e1f8476376f969a295d3d88fc22a1ecddd342e66ee26` for press, and `d067de9dd6097f08403deac771f2dd5fe579e33e9b6937003bfa73ba2944a338` for half squat.

### Measured results

One fresh-process headless run per clip on the Windows 11 x64 laptop with Intel Core i5-1155G7 and BlazePose Lite CPU inference. Throughput includes capture, inference, feature extraction, skeleton rendering to memory, counter updates, and streaming event export. Counter latency excludes feature extraction and export.

| Split / exercise | Frames | Annotated | Predicted | Absolute error | Event precision | Event recall | Processing FPS | Counter mean / max (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Development squat | 213 | 2 | 1 | 1 | 100% | 50% | 9.95 | 0.171 / 1.110 |
| Evaluation curl | 351 | 2 | 0 | 2 | Undefined | 0% | 13.59 | 0.138 / 3.620 |
| Evaluation press | 271 | 2 | 2 | 0 | 0% | 0% | 11.66 | 0.156 / 0.993 |
| Evaluation half squat | 450 | 2 | 0 | 2 | Undefined | 0% | 11.09 | 0.168 / 3.382 |

Held-out count **MAE was 1.33 reps per clip**. Micro-averaged event precision was **0/2 (0%)** and recall was **0/6 (0%)** at the stated tolerance. The two press intervals overlapped the two annotated movements, but the model's intervals were shorter. The first began 1,057 ms later and ended 905 ms earlier. The second began 715 ms later and ended 844 ms earlier. This separates count agreement from agreement on movement boundaries. Observed throughput in these runs was below the clips' nominal 30 FPS.

### Failure analysis and verification

- **Development squat:** Automatic selection discarded one attempt after loss of the tracked side. A separate fixed-right diagnostic on the same clip counted both movements with 213/213 usable frames and events at 1433–3633 ms and 4567–6700 ms. The default results above retain automatic selection.
- **Evaluation curl:** The close-up cut off wrists at parts of the movement. The model returned a pose in 226/351 decoded frames, and the counter had a usable primary angle in 210/351 (59.8%). It first armed at 3573 ms and later lost the locked side during the window. Neither annotated cycle passed all stages.
- **Evaluation half squat:** The selected hip was usable in all 450 frames, but the lowest smoothed angle was 116.9°, above the preset's 95° flexion endpoint. Both attempts returned to standing without confirming the opposite endpoint. The development footage used deeper weighted squats.
- **Evaluation press:** The two counts passed with 271/271 usable primary angles. The threshold-defined intervals and manual movement boundaries differ. More clips and independent annotations are needed to characterize timing errors.
- **Checks:** All 60 tests passed and `pip check` reported no broken requirements. Event records and summary values matched across CSV and JSON for all four clips. A 10-frame recorded preview showed the exercise readout alongside the angle overlay, and the webcam processed 10 frames with no detected pose or completed reps. A six-frame blank clip still exported the Phase 1 landmark and Phase 2 feature formats without an exercise selected.

```powershell
.\.venv\Scripts\fitvision.exe --video artifacts/squat.webm --exercise squat --side right --no-display --reps-out artifacts/phase3/dev-right-reps.json
.\.venv\Scripts\fitvision.exe --video artifacts/squat.webm --exercise squat --max-frames 10 --overlay-angles
.\.venv\Scripts\fitvision.exe --camera 0 --exercise bicep-curl --no-display --max-frames 10
```

Human movement measurements remain sensitive to projection, cropping, pose quality, and thresholds. A selected profile tests an angle cycle and can also respond to another movement that produces the same trajectory. Preview and camera smoke tests verify the pipeline on this machine. The small held-out sample does not establish general counting performance.

## 2026-12-10 · Phase 3.1

Preserved the Phase 3 counter as the default `fixed` mode. Added the `adaptive` detector, its calibration options, overlap-checked side handoffs, and separate image-space range targets. The new tests cover shallow and variable-amplitude cycles, onset and rest timing, irregular timestamps, noise, side disagreement and qualified handoffs, missing landmarks, long gaps, and export formats.

### Data separation and annotation

- **Development:** synthetic trajectories and the original FitnessScape squat. The adaptive settings were fixed before running either counter on the new evaluation clips.
- **Diagnostics:** the three previously inspected CDC excerpts from Phase 3. These show regression behavior and do not contribute to fresh evaluation metrics.
- **Fresh evaluation:** five excerpts from three additional public source files, with nine completed cycles and one zero-repetition clip. Demonstrators differ from the development clip. The new home press and its idle excerpt share a demonstrator who also appears in the prior CDC diagnostics. The two bar-curl excerpts show different demonstrators in the same source production.

| Clip | Source excerpt | Labeled cycles | Source and license |
| --- | --- | ---: | --- |
| EZ curl | 42.70–49.82 s | 3 | Colossus Fitness, CC BY 3.0. [Video](https://commons.wikimedia.org/wiki/File:Video_of_EZ_Bar_Curl_and_Straight_Bar_Curl.webm) |
| Straight-bar curl | 104.00–113.83 s | 2 | Colossus Fitness, CC BY 3.0. [Video](https://commons.wikimedia.org/wiki/File:Video_of_EZ_Bar_Curl_and_Straight_Bar_Curl.webm) |
| Home press | 18.50–36.90 s | 3 | CDC, U.S. public domain. [Video](https://commons.wikimedia.org/wiki/File:Muscle_Strengthening_at_Home_-_Overhead_Press.webm) |
| Bodyweight squat | 0.00–2.72 s | 1 | Danielflefil, CC BY-SA 4.0. [One pass of the GIF](https://commons.wikimedia.org/wiki/File:Bodyweight_Squats.gif) |
| Press idle | 2.00–9.50 s | 0 | CDC, U.S. public domain. [Video](https://commons.wikimedia.org/wiki/File:Muscle_Strengthening_at_Home_-_Overhead_Press.webm) |

Used timestamped source frames to mark departure and return before running either algorithm on the new excerpts. The annotations are approximate and use one annotator. The straight-bar excerpt begins as an earlier curl ends, so only complete cycles inside the window were labeled. Preparation writes local MJPEG excerpts at the decoded source resolution and nominal frame rate, without adding rest frames or replaying the GIF. [Fresh annotations](evaluation/phase31_annotations.csv)

Count MAE averages absolute count error per clip, including the zero-reference clip. For event precision, recall, and F1, an ordered one-to-one match requires start and end errors each at or below 700 ms. The report also matches events with interval IoU of at least 0.3 to estimate boundary MAE on overlapping movements and distinguish unmatched events from matches that missed the strict timing tolerance. Boundary MAEs report the matched sample sizes. Measurement coverage is the fraction of decoded frames with a usable primary angle under that counter's side policy.

### Reproduce the paired runs

Use the Phase 3 source downloads and preparation above for the diagnostic clips.

```powershell
New-Item -ItemType Directory -Force artifacts/phase31 | Out-Null
$clipAgent = 'FitVision/0.1 (local reproducibility benchmark)'
curl.exe -fLsS -A $clipAgent -o artifacts/phase31/curl-colossus.webm https://upload.wikimedia.org/wikipedia/commons/e/ec/Video_of_EZ_Bar_Curl_and_Straight_Bar_Curl.webm
curl.exe -fLsS -A $clipAgent -o artifacts/phase31/press-home.webm https://upload.wikimedia.org/wikipedia/commons/b/b9/Muscle_Strengthening_at_Home_-_Overhead_Press.webm
curl.exe -fLsS -A $clipAgent -o artifacts/phase31/squat-daniel.gif https://upload.wikimedia.org/wikipedia/commons/d/df/Bodyweight_Squats.gif
.\.venv\Scripts\python.exe evaluation/phase31.py prepare
.\.venv\Scripts\python.exe evaluation/phase31.py benchmark
.\.venv\Scripts\python.exe evaluation/phase31.py score
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m pip check
```

Original source SHA-256 values are `a8c89f5a9d41b8e459892cb149c0a90ff2694165aabdba9b6e801175eb2d5e27` (bar curls), `9469e503aae9bcf8fb21e4f58e0da5315e32971d4491b4b1c771ef9e662f6ac6` (home press), and `cd88dedbb9d897b31ddcad466bd9dcb57f7e69a53ab30a06ec63c8235cdaf12b` (bodyweight squat). Use a new results path when rerunning the benchmark.

The comparison uses the Windows 11 x64 laptop with Intel Core i5-1155G7, Python 3.11.9, and the same BlazePose Lite model for every run. Each algorithm starts with a fresh capture, pose estimator, and feature extractor. Each pair decodes the same frames and renders the skeleton in memory without display or per-frame disk writes. Algorithm order alternates between clips within each split. FPS includes decode, pose, geometry, skeleton rendering, and counter updates. Counter latency covers the update call only. Throughput and latency below pool the measured frames across one run per mode per clip. These are same-session comparisons and can vary with system load.

### Results

| Split / counter | Count MAE | Precision | Recall | F1 | Strict false positives | Coverage | FPS | Counter mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Development / fixed | 1.00 | 100% | 50% | 0.667 | 0 | 96.71% | 44.82 | 0.061 ms |
| Development / adaptive | 0.00 | 100% | 100% | 1.000 | 0 | 100% | 47.43 | 0.075 ms |
| Diagnostic / fixed | 1.33 | 0% | 0% | 0.000 | 2 | 86.85% | 54.45 | 0.048 ms |
| Diagnostic / adaptive | 0.67 | 100% | 66.7% | 0.800 | 0 | 86.85% | 53.56 | 0.064 ms |
| Fresh / fixed | 0.20 | 62.5% | 55.6% | 0.588 | 3 | 93.70% | 39.52 | 0.054 ms |
| Fresh / adaptive | 0.60 | 100% | 66.7% | 0.800 | 0 | 93.26% | 38.19 | 0.078 ms |

| Fresh clip | Reference | Fixed | Adaptive | Fixed strict matches | Adaptive strict matches |
| --- | ---: | ---: | ---: | ---: | ---: |
| EZ curl | 3 | 3 | 2 | 3 | 2 |
| Straight-bar curl | 2 | 1 | 1 | 1 | 1 |
| Home press | 3 | 3 | 3 | 0 | 3 |
| Bodyweight squat | 1 | 1 | 0 | 1 | 0 |
| Press idle | 0 | 0 | 0 | 0 | 0 |

On the **six fresh events both modes overlapped**, mean absolute onset error changed from **577.7 to 99.0 ms**, and mean absolute end error changed from **509.8 to 186.5 ms**. For all IoU-matched fresh predictions, fixed onset/end errors were 481.0/401.1 ms over eight events, and adaptive errors were 99.0/186.5 ms over six events. The three strict false positives in fixed mode all overlapped press annotations and failed the boundary tolerance. Both modes had zero unmatched predictions at IoU ≥ 0.3 and zero predictions on the idle excerpt. The adaptive coverage decrease came from the straight-bar curl.

On the two shared diagnostic press events, onset and end errors fell from 886.0/874.5 ms to 200.0/295.0 ms. Adaptive mode also counted both diagnostic half-squats and recorded **zero** as meeting the configured range target. Both modes missed the cropped diagnostic curls with 59.8% primary-angle coverage. The original fixed events and summaries reproduced exactly for all four Phase 3 clips. No adaptive side handoffs occurred in these clips. Synthetic tests demonstrate the conditions for allowing and rejecting them.

The fresh comparison shows improved timing and strict F1 and worse count MAE. Adaptive missed the last EZ curl and the short bodyweight squat that fixed counted. The detector finished the EZ clip in the returning phase without confirmed rest. On the squat, movement started before the detector could establish standing rest. It first calibrated at the bottom pause, 1,520 ms into the clip, with a measured hip angle of 48.4°. Both modes missed the same straight-bar curl, and the adaptive run had two tracking resets in the first half of that excerpt. Retaining fixed as the default preserves the stronger count result on this sample. More independent footage is needed to estimate how often these tradeoffs occur.

All **71 tests passed**, and `pip check` found no dependency conflicts. The adaptive CLI counted two development squat cycles and reproduced their CSV and JSON event values. Thresholds were left fixed after scoring the fresh data.

## 2026-12-10 · Phase 4

Implemented causal recognition windows, a mask-aware logistic regression baseline, a GRU, a temporal CNN, and optional routing to the existing rep counters. Training data and weights are kept under the ignored `artifacts/` directory.

### Dataset feasibility

| Candidate | Findings and use |
| --- | --- |
| MM-Fit RGB | The CC BY 4.0 release lists 20 workout recordings totaling 39.1 GB. The authors provide exercise-set frame boundaries and repetition counts, a reference camera, and a workout-to-participant mapping. The dataset includes all three target exercises and seven other exercises. FitVision extracted landmarks from short RGB excerpts on the CPU. [Zenodo RGB release](https://zenodo.org/records/7672767) · [Authors’ data notes and mapping](https://github.com/KDMStromback/mm-fit/blob/master/EDA.ipynb) |
| Multi-View Raw Video Dataset of Seven Fitness Exercises, v3 | The CC BY 4.0 listing describes 26 participants and front, side, and diagonal views, with clip-level exercise, form, subject, and angle labels. Its three roughly 3.11 GB archives contain the same videos in different arrangements. File download endpoints returned HTTP 403 in this environment. [Mendeley record and terms](https://data.mendeley.com/datasets/kgbb3yn47p/3) |

The MM-Fit pilot splits subjects before clip extraction and uses one original workout per selected subject. Training uses participant IDs 0, 1, 5, 6, and 7. Validation uses IDs 3 and 8. Test uses IDs 2, 4, and 9. The script selects a central seven-second excerpt from the first qualifying annotated set per target exercise, an annotated push-up or lunge set, and a between-set interval where available. The latter two sources map to `idle-other`. Participants may have different exercise coverage. Each excerpt is stored locally as 10 FPS MJPEG, sampled from the authors’ 30 FPS frame timeline and resized to at most 640 pixels wide. The manifest records each excerpt's original frame interval. All excerpts use the published left reference RGB stream.

The set annotations identify exercise intervals, with no manual per-frame action labels within sets. Spot-checked source frames and extracted clips for agreement with the workout timeline. Between-set excerpts are outside annotated sets and may contain setup, recovery, or unrelated movements. The pilot measures performance on MM-Fit’s scripted workout conditions, including mixed target exercise styles and naturally missing landmarks. It cannot estimate performance across camera viewpoints or unrestricted background activities. The training excerpts use 10 FPS pose input. The live pipeline can estimate pose at a different frame rate before placing the features on the recognition grid.

| Split | Participants and original videos | Curl clips | Squat clips | Press clips | Idle/other clips |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 5 | 5 | 5 | 5 | 10 |
| Validation | 2 | 2 | 2 | 2 | 4 |
| Test | 3 | 3 | 3 | 2 | 6 |

The 49 selected excerpts cover 343 seconds. One held-out workout had no qualifying shoulder-press interval long enough for the seven-second excerpt. The other two held-out participants supply the press examples.

MediaPipe processed 3,430 sampled RGB frames and produced 539 temporal windows. In the order curl, squat, press, idle/other, counts were 55/55/55/110 for training (275), 22/22/22/44 for validation (110), and 33/33/22/66 for test (154).

### Reproduction

~~~powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-recognition-windows.txt
.\.venv\Scripts\python.exe evaluation/mmfit.py
.\.venv\Scripts\python.exe -m fitvision recognition inspect artifacts/phase4/mmfit/manifest.csv
.\.venv\Scripts\python.exe -m fitvision recognition prepare artifacts/phase4/mmfit/manifest.csv artifacts/phase4/mmfit-windows.npz
.\.venv\Scripts\python.exe -m fitvision recognition train artifacts/phase4/mmfit-windows.npz artifacts/phase4/models
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m pip check
~~~

The benchmark uses 20 samples per window at 100 ms spacing and a 500 ms hop. Splits are grouped by subject and original recording, and overlapping windows are correlated within a recording. Test reports include four-class accuracy and macro F1 with abstentions counted as misses, forced scores without confidence gating, and per-class precision, recall and support. The test run accepts predictions only when confidence is at least 0.60 and 25% or more feature values are observed. Latency is batch-one classifier wall time including feature scaling and probability output, measured on CPU after 20 warmups over 100 timed test windows. It excludes video decode, pose estimation, and routing.

### Training and held-out results

All 275 training windows met the feature coverage requirement. The run used seed 1701, 32 hidden units/channels, 0.2 dropout, a 0.001 learning rate, batch size 64, at most 30 epochs, and patience of seven. The GRU selected epoch 13 and stopped at epoch 20. The CNN selected epoch 3 and stopped at epoch 10. Selection used ungated validation macro F1 and the validation loss tiebreak. Inference ran on the Intel Core i5-1155G7 with one configured PyTorch thread and PyTorch 2.9.1+cpu.

| Model | Test accuracy | Test macro F1 | Forced accuracy | Forced macro F1 | Coverage | Abstained | Parameters | Median / p95 CPU latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic regression | 88.3% | 0.918 | 90.3% | 0.917 | 96.1% | 6/154 | 884 | 0.272 / 0.537 ms |
| GRU | 55.2% | 0.738 | 78.6% | 0.833 | 55.2% | 69/154 | 11,844 | 2.378 / 3.771 ms |
| Temporal CNN | 30.5% | 0.417 | 76.0% | 0.813 | 30.5% | 107/154 | 19,524 | 1.161 / 2.426 ms |

| Test class | Support | Logistic precision / recall | GRU precision / recall | CNN precision / recall |
| --- | ---: | ---: | ---: | ---: |
| Bicep curl | 33 | 88.9% / 97.0% | 100% / 33.3% | 0% / 0% |
| Squat | 33 | 80.5% / 100% | 100% / 90.9% | 100% / 9.1% |
| Shoulder press | 22 | 100% / 100% | 100% / 100% | 100% / 100% |
| Idle/other | 66 | 100% / 74.2% | 100% / 33.3% | 100% / 33.3% |

CNN curl precision uses the report’s zero-division convention because it accepted no curl predictions. Both temporal models made zero errors among the predictions they accepted on this split, while abstaining on many windows. Forced scores show that abstention explains part of the drop. Logistic regression still led with forced classification. It labeled four idle/other windows as curl and eight as squat. Its forced accuracy ranged from 85.5% to 93.2% across the three test participants.

The confusion matrices use the prediction order curl, squat, press, idle/other, unknown. The true labels are the four target classes. The offline report includes all three matrices, validation metrics, and epoch histories.

| True class | Logistic regression | GRU | Temporal CNN |
| --- | --- | --- | --- |
| Curl | 32, 0, 0, 0, 1 | 11, 0, 0, 0, 22 | 0, 0, 0, 0, 33 |
| Squat | 0, 33, 0, 0, 0 | 0, 30, 0, 0, 3 | 0, 3, 0, 0, 30 |
| Press | 0, 0, 22, 0, 0 | 0, 0, 22, 0, 0 | 0, 0, 22, 0, 0 |
| Idle/other | 4, 8, 0, 49, 5 | 0, 0, 0, 22, 44 | 0, 0, 0, 22, 44 |

The test has only three people, one reference camera per workout, and overlapping windows from short labeled excerpts. Offline scores describe this split at the preset confidence threshold. They do not measure exercise switching across real workout transitions or validate automatic repetition totals.

### Streaming and regression checks

~~~powershell
.\.venv\Scripts\fitvision.exe --video artifacts/phase4/mmfit/clips/w00-00.avi --auto-model artifacts/phase4/models/gru.pt --no-display --recognition-out artifacts/phase4/gru-stream.jsonl --reps-out artifacts/phase4/gru-stream-reps.json --summary-out artifacts/phase4/gru-stream-summary.json
.\.venv\Scripts\fitvision.exe --video artifacts/squat.webm --auto-model artifacts/phase4/models/logistic.pt --no-display --recognition-out artifacts/phase4/logistic-external-stream.jsonl --summary-out artifacts/phase4/logistic-external-summary.json
.\.venv\Scripts\fitvision.exe --video artifacts/squat.webm --exercise squat --no-display --reps-out artifacts/phase4/manual-fixed-check.json
.\.venv\Scripts\fitvision.exe --video artifacts/squat.webm --exercise squat --counter adaptive --no-display --reps-out artifacts/phase4/manual-adaptive-check.json
~~~

On the 70-frame MM-Fit squat excerpt, the GRU routed to squat at 2,900 ms, accepted 11/11 windows, and produced two fixed-counter events after routing. The full preview-free loop processed 34.08 FPS, with a mean of 0.771 ms per frame for recognition and rep updates together. These totals are a streaming smoke check.

Repeating the GRU smoke check with `--counter adaptive` routed at the same timestamp and finished during an unfinished return, with zero completed events. It wrote the requested CSV event and session reports.

On the original FitnessScape squat clip, logistic regression routed to idle/other despite accepting 11/11 windows. Automatic mode produced zero events. The manual fixed and adaptive counters produced one and two events respectively, exactly matching their earlier event exports. The external clip exposes an exercise prediction failure that the within-MM-Fit results did not capture. Manual selection with the fixed counter remains the default.

All **86 tests passed** and `pip check` found no broken requirements. The new tests cover group and exact-copy leakage, timestamp alignment, missing masks, model and checkpoint dimensions, abstentions, and completing a rep before an automatic route change.

### Verification rerun

The live MM-Fit annotation archive reproduced the same 49-excerpt plan. Preparing the existing RGB excerpts again reproduced the original 539 feature windows. The updated archive links each window to its manifest record and clip-relative timestamps, and preparation rejects exact duplicate files within a split. The new checkpoints save the confidence threshold used in evaluation. The report breaks out accepted coverage and accuracy by participant and original video. The streaming router restarts its hold when classification windows are skipped, and a long gap clears an unlocked route.

~~~powershell
New-Item -ItemType Directory -Force artifacts/phase4/verification | Out-Null
.\.venv\Scripts\python.exe evaluation/mmfit.py --plan-only
.\.venv\Scripts\python.exe -m fitvision recognition inspect artifacts/phase4/mmfit/manifest.csv
.\.venv\Scripts\python.exe -m fitvision recognition prepare artifacts/phase4/mmfit/manifest.csv artifacts/phase4/verification/windows-with-provenance.npz
.\.venv\Scripts\python.exe -m fitvision recognition train artifacts/phase4/verification/windows-with-provenance.npz artifacts/phase4/verification/models
~~~

The rerun matched the original training histories, best epochs, test scores, confusion matrices, and coverage exactly. Classifier-only median/p95 CPU latency was 0.304/0.588 ms for logistic regression, 2.350/3.317 ms for the GRU, and 0.910/1.482 ms for the CNN. The CNN abstained on all 44 test windows from workout `w20`. The rerun report is at `artifacts/phase4/verification/models/metrics.json`.

Using the retrained checkpoints reproduced the streaming labels, accepted window counts, and repetition totals above. The manual squat exports matched the prior fixed and adaptive exports byte for byte.

All **89 tests passed**, and `pip check` found no dependency conflicts.

## Phase 5 · Interactive workout analytics

Added a loopback-only Streamlit interface for recorded uploads. The app reuses the CLI's pose, feature, fixed and adaptive counting, and automatic routing code. It adds silent H.264 playback, interactive bilateral angle and velocity charts, repetition and coverage summaries, and CSV and JSON downloads. An analysis uses a temporary directory and removes it on exit. The existing models, exercise thresholds, and benchmark results were preserved.

### Recorded-video verification

Uploaded the seven-second MM-Fit `w00-00.avi` squat excerpt in Microsoft Edge and verified the resulting overlays, playback and seeking, charts, repetition table, and download controls. The screenshots use this real excerpt with FitVision overlays. [Dashboard](docs/workout-overview.jpg) · [Repetition table and downloads](docs/workout-reports.jpg) · [MM-Fit RGB release, CC BY 4.0](https://zenodo.org/records/7672767)

| Squat clip setup | Counter output | Primary-angle coverage | Classification coverage |
| --- | ---: | ---: | ---: |
| Manual fixed | 4 | 100% | — |
| Manual adaptive | 1 | 100% | — |
| Automatic GRU with fixed | 2 | 57.1% | 11/11 |
| Automatic GRU with adaptive | 0 | 57.1% | 11/11 |

Both GRU runs routed to squat at 2.9 s. Adaptive counting finished with an open attempt in both setups. Manual fixed reps averaged 1.10 s and 71.2° of observed primary-joint range. Running the application backend and CLI on the same squat, curl (`w00-07.avi`), and press (`w00-04.avi`) excerpts produced identical fixed-mode event records for all three exercises. The outputs were four, two, and two events, respectively. These clips verify integration. Their outputs do not establish count accuracy or exercise-recognition generalization.

In the fixed-squat app-backend verification on an Intel Core i5-1155G7, the pipeline ran at 13.3 FPS with 63.0 ms mean and 148.3 ms maximum pose inference time. The 70-frame analysis took 12.0 s including setup and video encoder finalization. Timings varied across local runs. Local integration reports live in `artifacts/phase5/`.

### Reproduction

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-app-windows.txt
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m pip check
```

Use the pose model and optional recognition checkpoint setup in [README.md](README.md#workout-analytics-app). All **94 tests passed**, including five application smoke tests, and `pip check` found no dependency conflicts. The smoke tests cover the default controls, invalid files, absent checkpoints and poses, H.264 output, report controls, session clearing, and cleanup after success and failure.

## Phase 6 · Portfolio release verification

The release review preserved the exercise thresholds, adaptive presets, feature settings, classifier thresholds, and historical timing. The dashboard now derives the initial chart joint from the shared exercise profile, which selects the primary elbow for shoulder press. Removed one unused import and added coverage for the default chart joint.

### Functional checks

- The physical integrated webcam delivered 15 frames through the bounded headless CLI. Zero frames had a detected pose in that sample. No webcam imagery was saved. A separate recorded run recovered 33 indexed landmarks on all 213 frames and exported matching timestamps in landmark JSONL and feature CSV/JSON. The plot command rendered the hip and knee traces.
- The public FitnessScape clip emitted one manual fixed event and two manual adaptive events. The logistic checkpoint routed to `idle-other` at 2.9 seconds, accepted 11/11 windows, and emitted zero automatic events.
- The browser verified a real Streamlit upload, H.264 playback and seeking, both joint charts, four fixed squat events, the repetition table, all four report downloads, automatic GRU routing with two fixed events, and clearing the session. The screenshots use this run. [Overview](docs/workout-overview.jpg) · [Repetition table and downloads](docs/workout-reports.jpg)

### Reproduction and preserved evidence

| Experiment | Release rerun |
| --- | --- |
| Phase 1–2 video and geometry | Redownloaded the FitnessScape clip and the versioned Google model and checked both SHA-256 values. Recovered all 213 pose frames, 1,451 usable raw joint slots, and 6.125° mean absolute disagreement across six comparisons. [Hand-marked points](evaluation/phase2_reference_points.csv) |
| Phase 3 fixed counting | Regenerated the three CDC excerpts. The four fixed event lists matched the historical exports, and scoring reproduced held-out count MAE 1.333, with zero of six reference events matching both boundaries within 700 ms. [Annotations](evaluation/phase3_annotations.csv) |
| Phase 3.1 paired counting | Regenerated the five additional excerpts. All eight generated evaluation video files matched their historical hashes, and all 18 paired event and session records matched. A fresh Wikimedia request returned HTTP 429 for the bodyweight squat GIF, so source-dependent regeneration used the preserved originals. The preceding Phase 3 and 3.1 sections give the source links and expected hashes. [Annotations](evaluation/phase31_annotations.csv) · [Historical comparison](evaluation/results/phase31_comparison.json) |
| Phase 4 recognition | Reacquired all 49 MM-Fit excerpts and matched the 49 manifest-listed file hashes and the manifest. Reprepared 539 windows, 275 train, 110 validation, and 154 test. Retraining reproduced the best epochs, histories, validation metrics, held-out scores, confusion matrices, and coverage. [Manifest snapshot](evaluation/phase4_mmfit_manifest.csv) · [Historical pilot](evaluation/results/phase4_pilot.json) · [Historical verification](evaluation/results/phase4_verification.json) · [Release rerun](evaluation/results/phase6_recognition_rerun.json) |

The legacy manifest snapshot documents paths relative to the generated dataset directory. Run the MM-Fit acquisition command to build a local manifest with those clips beside it. Videos, raw local output, generated feature archives, and weights are kept under ignored directories. The small reports and annotations retain the numerical evidence. FitVision attributes the two screenshot derivatives to the CC BY 4.0 MM-Fit RGB release. The public squat is CC BY 3.0, and the downloaded pose model is Apache 2.0. [MM-Fit RGB](https://zenodo.org/records/7672767) · [FitnessScape squat](https://commons.wikimedia.org/wiki/File:Squat_-_exercise_demonstration_video.webm) · [Model card](https://storage.googleapis.com/mediapipe-assets/Model%20Card%20BlazePose%20GHUM%203D.pdf#page=2)

### Controlled dashboard benchmark

```powershell
& .\.venv\Scripts\python.exe evaluation/phase6.py artifacts/phase4/mmfit/clips/w00-00.avi artifacts/phase4/models/gru.pt artifacts/phase6-application.json
```

The clip has 70 frames at 10 FPS, and all 70 frames yielded poses in each run. Used Windows x64, CPython 3.11.9, MediaPipe 0.10.32, and an Intel Core i5-1155G7. Three rounds rotate the order of manual fixed, manual adaptive, and automatic fixed with the historical GRU. MediaPipe and the counter start fresh for every analysis. The benchmark warms the PyTorch runtime once and includes checkpoint loading in each automatic full analysis. Each stage value is the median of per-trial mean latency.

| Mode | Pose ms/frame | Features ms/frame | Counter ms/update | Classifier ms/window | Frame-loop FPS | Full analysis FPS | Full analysis seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Manual fixed | 19.728 | 0.396 | 0.062 | — | 42.05 | 29.53 | 2.371 |
| Manual adaptive | 26.592 | 0.563 | 0.142 | — | 30.44 | 25.96 | 2.697 |
| Automatic GRU and fixed | 20.685 | 0.426 | 0.067 | 1.493 | 39.59 | 33.02 | 2.120 |

Counter timing covers the selected counter's update only. Manual modes called it 70 times per run. Automatic mode called it 40 times and evaluated the GRU 11 times. Classifier timing includes window feature scaling and probabilities. Frame-loop FPS includes decoding, overlays, and frame writes to the encoder. Full analysis FPS divides decoded frames by wall time around `analyze_video`, including setup, H.264 finalization, reports, and temporary-file cleanup. Browser transport and rendering are outside the benchmark. The actual browser session independently showed 14.1 frame-loop FPS for the same fixed clip while other verification tasks ran. Timings varied even in the controlled trials and support a throughput measurement for this input, with limited evidence for a speed ranking. [All nine trials](evaluation/results/phase6_application.json)

The separately rerun held-out classifier timer recorded median/p95 latency of 0.391/1.132 ms for logistic regression, 2.888/5.218 ms for GRU, and 1.546/3.240 ms for CNN. These are batch-one component measurements. The Phase 4 tables above preserve every historical latency.

### Test and dependency checks

A fresh 64-bit Python 3.11 environment installed all three Windows requirement sets and the editable package. The complete suite passed **95 tests**, with zero skips. `pip check` found no broken requirements. The unused import and variable scan passed. The Windows clone test uses the local release commit because the project has no configured remote.

## Phase 7 · Equipment detection infrastructure

Started from the clean V1 baseline `6e60e73` on `phase7/equipment-detection`. The Windows checkout uses CPython 3.11.9, PyTorch 2.9.1+cpu, NumPy 2.2.6, OpenCV 4.12.0 contributed build and MediaPipe 0.10.32. CUDA was unavailable on the local Intel Iris Xe laptop.

Prepared source-grouped data tooling, a local CVAT protocol, a pinned YOLOX-Nano Kaggle recipe, and a standalone ONNX detection and evaluation CLI. FitFuel and xiaoshis Workspace list CC BY 4.0 and the required labels, but their original image rights, class counts and group independence were unverified. Rights-cleared gym recordings with manually reviewed boxes are the primary dataset plan. The accepted Phase 7 dataset contains zero images and zero boxes. [Dataset findings and reproduction](docs/EQUIPMENT.md)

V1 passed 95 tests before the change. The checkout passed 114 tests after the Phase 7 additions, and `pip check` passed. On synthetic fixtures a CPU smoke run completed one training epoch, validation, checkpoint export and test reporting with failure images. A separate 416×416 transfer-only smoke export ran on ten decoded MM-Fit frames with OpenCV DNN and ONNX Runtime 1.23.2 on CPU. Raw output differences peaked at 0.02955 network-input pixels and 0.000039 probability. Both runtimes returned the same detection counts per frame. These checks verify runtime wiring and numerical compatibility. Real equipment model training and evaluation await an approved corpus.

## V2 · Integrated movement and vision verification

Implemented and tested greedy IoU, Kalman/Hungarian and two-pass trackers. On the identical 48-frame fixture the two-pass tracker reached MOTA 0.958, IDF1 0.979 and HOTA 0.870 at stride one. Stride three reduced HOTA to 0.829. Real pose with manually supplied equipment boxes matched 10/12 wrist assignments in a sparse MM-Fit dumbbell clip. The cropped barbell diagnostic produced 8/8 abstentions where torso scale was unavailable. These are controlled and diagnostic evidence. Real equipment model quality, detector-driven tracking and the paired recognition improvement await a reviewed corpus.

Using three rotated Windows trials on the 70-frame squat excerpt, pose-only analysis with timing enabled reached 31.05 full FPS. Pose plus pretrained foreground reached 26.77 full FPS, with foreground p50/p95 of 5.26/16.13 ms. On the same 416×416 detector fixture, OpenCV DNN ran at 6.67 full FPS and two-thread ONNX Runtime at 16.87 full FPS. The detector fixture had an untrained equipment head. The V2 report records memory, initialization, encoding and other stage measurements, licensing, data limitations and reproduction commands. [V2 results](docs/V2.md)

A separate V1 checkout and the V2 checkout processed the same 70-frame real squat clip with the same pose weights and default fixed counting. Each produced four repetitions with byte-identical landmark JSONL, feature CSV, repetition JSON and session JSON. A fresh Windows install passed 132 automated tests and `pip check`. The Streamlit loopback health endpoint and automated app flows passed.

## Phase 10 research

The dataset audit and training study are described in [Phase 10](docs/PHASE10.md). Six exercise classifiers were fitted with grouped train, validation, calibration and fresh test roles. On three new productions, LightGBM validation selection transferred weakly, and the stronger descriptive GRU result still failed unsupported rejection. Nano and Tiny were trained as historical detector pipeline checks; both scored zero validation AP. The Phase 10 release includes asset-specific rights review, 165 unreviewed equipment candidates, new COCO sports-photo evaluation, and a fresh sparse tracking comparison. No candidate advanced to a production default.

## Phase 11 deployment research

Added an opt-in local service around the existing analyzer, with bounded uploads, process-isolated jobs, job expiry and Prometheus telemetry. Measured service overhead with 20 real video jobs and reproduced legacy outputs. Verified Nano can memorize a four-frame diagnostic cohort and isolated learning-rate warm-up as a contributor to zero historical validation AP. The schedule candidate remains experimental. [Methods and results](docs/PHASE11.md)

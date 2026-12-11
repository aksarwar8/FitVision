# FitVision architecture

```text
OpenCVSource -> VideoFrame -> MediaPipePoseEstimator -> PoseResult
                    |                                  |
                    +----------> process_stream <-------+
                                   |          |
                              draw_pose    RunMetrics
                                   |
                         CLI preview / JSONL
```

| Module | Responsibility |
| --- | --- |
| `video` | Open and release a local video or webcam. Yield BGR frames with stream-relative timestamps. |
| `pose` | Define the estimator contract and landmark records. Convert BGR to RGB and run MediaPipe Tasks with the CPU delegate. |
| `render` | Draw BlazePose connections and visible points on a copy of the frame. Optionally add a joint-angle overlay. |
| `geometry` | Convert normalized coordinates to pixels and compute vector angles, distances, and distance ratios with NumPy. |
| `features` | Gate landmarks on quality and maintain a causal, timestamp-aware smoother for each joint. It consumes the shared landmark records. |
| `pipeline` | Run inference, rendering, optional feature extraction, and sinks in stream order. Time extraction and inference separately. |
| `feature_io`, `plot` | Stream CSV or JSON exports and generate offline angle trajectory PNGs. |
| `exercises`, `repetitions` | Define configurable exercise profiles and count completed cycles from the existing feature and landmark records. |
| `adaptive` | Detect movement cycles from observed rest and reversal, track side confidence, and assess range targets separately. |
| `recognition` | Prepare causal feature windows, train CPU classifiers, and route a stable automatic label to an existing counter. |
| `rep_io` | Stream completed repetition events and write the final session summary. |
| `cli` | Parse configuration, manage resources, and connect preview, exports, and offline plotting. |

## Data and timing

- `VideoFrame` carries a zero-based decoded frame index, an integer timestamp in milliseconds, and the BGR image. File timestamps come from the decoder. Missing, duplicate, or regressing positions fall back to the frame index and reported FPS, or 30 FPS if the source FPS is unavailable. The final timestamp is clamped to at least one millisecond after the previous frame.
- Webcam timestamps use monotonic elapsed time at successful read completion, relative to the first frame. Camera drivers may buffer frames, so this measures when frames reach the application.
- MediaPipe runs synchronously in `VIDEO` mode for both sources, keeping temporal tracking and one call per decoded frame. Open a fresh estimator per stream so timestamps and tracking state start fresh.
- `PoseResult` carries normalized image-space landmarks by BlazePose index and the elapsed time of `detect_for_video`. The adapter preserves visibility and optional landmark presence, drops nonfinite coordinates without shifting indices, and returns an empty tuple when no pose is available. The Phase 1 landmark JSONL export retains its original fields.
- The processing FPS clock includes capture, color conversion, inference, rendering, and enabled sinks. It excludes model and capture initialization and teardown. Mean and maximum inference latency include the first frame and exclude preprocessing, landmark conversion, rendering, and output. Rendering runs in headless mode so it is included in processing FPS.

## Error handling

- Missing paths, sources that cannot open, files with no decodable frames, and invalid models produce a diagnostic and a nonzero CLI exit.
- For a video that has yielded frames, OpenCV's failed read can indicate EOF or a decode failure. FitVision stops cleanly and warns if reported metadata suggests the stream ended early. Video metadata can be approximate.
- Camera reads retry up to five consecutive failed reads, with a short delay between attempts. A successful read resets the failure count. Device drivers can still block inside a read.
- Context managers release capture, model, export, and preview resources on normal exit or failure. An interrupted export can contain valid rows written before processing stopped. Existing exports are protected from overwrites.

## Joint geometry

Coordinates are measured in the decoded image, with origin at the top left, x rightward, and y downward. Convert each normalized point as `(x_px, y_px) = (x * width, y * height)`. This makes distances and angles aspect-ratio correct for square pixels. The feature stage uses x and y only. Finite coordinates within `[0, 1]` pass the bounds check. Out-of-frame and invalid coordinates are missing and are never clipped into an angle. Left and right refer to the subject.

For a triplet `A, B, C`, the joint is at `B`. Form the unit vectors `u = (A - B) / ||A - B||` and `v = (C - B) / ||C - B||`. The implementation rescales each arm before taking its norm and rejects lengths at or below `1e-9` in the input coordinate units. With `d = clip(u · v, -1, 1)`, the angle is `atan2(||u - d*v||, d)` converted to degrees. This yields `[0°, 180°]` and keeps resolution near the parallel and antiparallel limits.

Euclidean distance is `||A - B||₂`. Body-relative distance divides it by the length of a caller-supplied reference segment in the same coordinate space, such as shoulder width. A missing or degenerate reference produces a missing result. These reusable distances are available to later consumers. The per-frame schema exports the angle features below.

| Joint | Landmark triplet | Left indices | Right indices |
| --- | --- | --- | --- |
| Elbow | Shoulder, elbow, wrist | 11, 13, 15 | 12, 14, 16 |
| Shoulder | Hip, shoulder, elbow | 23, 11, 13 | 24, 12, 14 |
| Hip | Shoulder, hip, knee | 11, 23, 25 | 12, 24, 26 |
| Knee | Hip, knee, ankle | 23, 25, 27 | 24, 26, 28 |
| Ankle | Knee, ankle, foot index | 25, 27, 31 | 26, 28, 32 |

All three landmarks must pass visibility, optional presence, and bounds checks. A landmark can be valid while its joint measurement is missing if the segments are degenerate. Landmark visibility must be available for feature extraction. A backend that omits landmark presence uses visibility and bounds alone. These thresholds measure signal availability and cannot establish landmark accuracy.

## Temporal features

- For each valid angle `xₜ`, the exponential moving average uses `α = 1 - exp(-Δt / τ)` and `sₜ = sₚ + α(xₜ - sₚ)`. Here `Δt` is the elapsed time since that joint's previous valid observation and `τ` is the configurable time constant. The defaults are `τ = 150 ms` and a maximum observation interval of `250 ms`.
- Unsigned angles produce signed angular velocity `(sₜ - sₚ) / (Δt / 1000)` in degrees per second. Negative velocity indicates a decreasing angle. The first observation and the first observation after a reset have missing velocity.
- Missing frames emit missing raw angle, smooth angle, and velocity. A joint can reuse its last valid state across a short gap. It resets if the elapsed interval exceeds the configured maximum, including when no intervening frames were decoded. With zero smoothing time, the smoother passes through raw angles and still honors gap handling.
- Asymmetry for each joint type is `abs(s_left - s_right)` in degrees and requires a valid measurement on both sides of the current frame. Camera perspective can create apparent asymmetry.
- One extractor instance belongs to one stream and accepts strictly increasing timestamps. It uses the current frame and the last valid state for each joint. Feature timing measures only quality checks, geometry, and temporal updates. Serialization, rendering, and display remain in processing FPS.

## Exercise profiles and state machine

The pipeline passes the frame's Phase 2 smoothed angles and shared landmark records to an optional counter before calling rendering and export sinks. Rep counting uses one state machine per stream, with no model or video dependency inside the state machine. An exercise selection enables the existing feature extractor automatically. Runs without an exercise continue through the original preview and feature paths.

| Profile | Starting endpoint | Primary | Secondary | Flexion at or below | Extension at or above | Min. range | Min. duration |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| `bicep-curl` | Extended | Elbow | Shoulder | 75° | 145° | 55° | 550 ms |
| `squat` | Extended | Hip | Knee | 95° | 148° | 45° | 650 ms |
| `shoulder-press` | Flexed | Elbow | Shoulder | 110° | 152° | 40° | 550 ms |

The squat uses the hip because the ankle required for a knee angle was frequently unavailable on the development clip. The curl and press presets start from elbow angle ranges and synthetic cycles. They were fixed before scoring the CDC excerpts. The press evaluates a bottom–top–bottom cycle. The secondary joint is reported when observed and does not gate the transition.

A JSON profile can override `primary_joint`, `secondary_joint`, `starts_at`, `flexion_deg`, `extension_deg`, `min_amplitude_deg`, `min_duration_ms`, and the shared defaults below. CLI `--side` overrides the profile's `strategy`.

| Profile field | Default | Use |
| --- | --- | --- |
| `strategy` | `auto` | One visible side, an explicit side, or a strict bilateral average. |
| `min_visibility` | 0.5 | Each landmark in the joint triplet must meet this visibility in addition to passing Phase 2 quality checks. |
| `hysteresis_deg` | 8° | Departure requires an angle at least this far beyond the endpoint threshold toward the opposite endpoint. |
| `endpoint_hold_ms` | 65 ms | Confirm the opposite endpoint and completion endpoint over consecutive usable samples in the endpoint band. |
| `max_gap_ms` | 250 ms | Reset and discard an active attempt when time since the last usable primary measurement exceeds this value. |
| `max_duration_ms` | 12,000 ms | Reset attempts that exceed this elapsed time. |
| `min_coverage` | 0.65 | Fraction of decoded frames within the cycle with a usable primary measurement. |

1. **Unknown.** Arm on a usable sample in the profile's start band. Between sides ready to arm, automatic selection ranks the minimum visibility across the primary triplet and breaks ties to the left. The selected side stays locked. If tracking expires, automatic selection can choose a different side once it sees a valid starting endpoint.
2. **Extended or flexed.** Record the most recent usable sample before departure as the start anchor. Moving out past the hysteresis distance starts a contracting attempt.
3. **Contracting.** Confirm the opposite endpoint using the hold time. Returning to the start band before that confirmation discards the attempt. Arrival at the confirmed opposite endpoint enters flexed or extended, depending on the exercise.
4. **Returning.** Depart the opposite endpoint by the hysteresis distance, then confirm the original endpoint. Emit a completed event only when minimum duration, range, and coverage pass. Set the completion sample as the next anchor.

Short missing intervals freeze the phase and break any pending endpoint hold. Only observed endpoints advance the machine. A gap beyond the maximum clears the attempt even if the next decoded frame arrives in an endpoint band. Fixed-side and bilateral modes never vary the selected source. In bilateral mode both sides must meet each endpoint and the mean drives departure and range analytics. The counter treats timestamps as strictly increasing. An attempt still underway at the end is reflected in the summary without a completion event.

The reported start is the last usable sample before hysteresis departure. Turnover is the first sample of the confirmed opposite-endpoint hold. End is the confirmation sample at the original endpoint. Contraction and return durations measure the intervals on either side of turnover, including any dwell within those intervals. These phase names describe cycle order, including for a squat descent. Minima, maxima, and ranges are computed on observed smoothed angles. Asymmetry is the mean absolute difference between left and right primary angles over usable paired observations. Coverage uses decoded frames, including frames with missing measurements. The session also records coverage across the run and averages duration and range over completed events. The update timer covers quality selection, the state machine, and its analytics. File writing and overlays are included in processing FPS.

## Adaptive movement cycle detector

The pipeline accepts either counter through the same interface. Both use the same Phase 2 angles, velocities, and visibility gate. The original fixed thresholds, defaults, and output schema remain available via `--counter fixed`. Adaptive mode adds three event fields and three session fields while keeping the shared movement measurements.

1. **Calibrate rest.** Require a low-speed segment within the rest band. With `rest_angle_deg` supplied, calibrate only near that reference. With automatic calibration, allow slow adjustment of the rest angle while idle and freeze it during an attempt. The directed angle is decreasing for curls and squats and increasing for presses.
2. **Confirm onset.** Require movement away from rest with both sustained velocity and minimum displacement. Report the observed sample immediately before the sustained departure as the start. There is no future-frame input.
3. **Confirm reversal.** Track the furthest observed angle in the outbound direction. Require a sustained change of direction and movement back from that extremum. Reject insufficient excursions. The peak's timestamp is the turnover.
4. **Confirm return.** Require low velocity within the band around the calibrated rest. The first sample of the confirmed hold becomes the estimated end. Emit at `confirmed_ms` after the full hold and the duration, amplitude, and coverage checks. A second excursion before confirmed rest does not create a second event.

Visibility confidence uses the minimum score among the primary joint's three landmarks. In auto mode the confidence is updated with a timestamp-aware exponential average that decays toward zero when a side is missing. The selected side is held during motion while it is usable. An observed alternate can take over during a dropout only after a continuous jointly measured overlap with compatible angle and velocity, a valid alternate velocity on the takeover frame, and an angle jump within the configured tolerance. At rest the alternate can also take over after compatible overlap and a confidence advantage of 0.1. Explicit side modes never switch. The bilateral mode requires both primary measurements and uses their means. A missing sample breaks pending confirmation. The first reacquired sample contributes its observed angle but cannot confirm a phase via a velocity spanning the gap. Longer gaps reset the attempt and calibration.

An adaptive cycle can complete at a range below the configured targets. `range_target_met` requires evidence that the extension and flexion thresholds were both reached on a single selected side during the event. In bilateral mode both sides must reach each threshold in the same sample. Target evidence and coverage include observed frames only. `measurement_side` identifies the side at onset, and `side_switches` tracks source changes within the event. The range flag assesses an image-space threshold, with sensitivity to viewpoint and smoothing.

| Adaptive parameters | Default |
| --- | --- |
| `min_cycle_amplitude_deg` | Curl 24°, squat 23°, press 22° |
| `onset_displacement_deg`, `onset_speed_deg_s`, `onset_hold_ms` | 5°, 18°/s, 65 ms |
| `reversal_displacement_deg`, `reversal_speed_deg_s`, `reversal_hold_ms` | 5°, 14°/s, 65 ms |
| `rest_band_deg`, `rest_speed_deg_s`, `rest_hold_ms`, `rest_angle_deg` | 12°, 14°/s, 100 ms, inferred |
| `confidence_ms` | 220 ms |
| `handoff_angle_deg`, `handoff_speed_deg_s`, `handoff_hold_ms` | 12°, 50°/s, 100 ms |

The handoff jump limit is the angle tolerance plus the velocity tolerance times the inter-sample interval in seconds. Adaptive mode uses the exercise profile's duration, maximum gap, coverage, visibility, direction, and angle targets. The adaptive displacement and hold parameters govern phase changes. The fixed profile's amplitude, hysteresis, and endpoint-hold settings apply to fixed mode. Adaptive confirmation can miss very slow excursions, immediate transitions between reps, and cycles with insufficient rest at the beginning or end. The Phase 2 causal smoother also shifts estimated boundaries in time.

## Temporal exercise recognition

`recognition.dataset` verifies splits before any overlapping windows are created. A participant, original-video ID, resolved video path, or exact file hash cannot cross splits. A file hash may appear under only one path per split. Intervals on a video cannot overlap. A fresh Phase 2 extractor and window buffer at each annotation boundary prevent a feature window spanning two labels. Each archived window references a zero-based entry in the segment catalog, which records class, subject, source, view, license, local video filename, annotation interval, and the one-based manifest record when available. Window timestamps refer to the supplied clip. The MM-Fit manifest also records its original RGB frame interval.

Recognition reads 10 smoothed bilateral angles, their 10 angular velocities, and 24 body-relative coordinates from the shoulders, elbows, wrists, hips, knees, and ankles. The relative coordinates are aspect-correct pixel coordinates centered at the midpoint of both hips and divided by the median visible hip-to-shoulder segment length. Missing coordinates, degenerate body references, and missing measurements remain missing. The archive stores timestamped values and boolean observation masks. Observed training values alone determine standardization. Model inputs replace missing normalized values with zero and append the mask.

The default window includes 20 samples at 100 ms spacing, with a hop of five samples. Each grid timestamp uses the most recent row at or before that timestamp, held for at most 150 ms. A stale sample is missing. A long gap clears the buffer and starts a new grid. Both offline preparation and streaming use this code. A checkpoint records the feature version, window timing, label order, scaler, minimum coverage, and confidence threshold. Older checkpoints use a 0.60 confidence threshold. Runtime loads CPU tensors with PyTorch weights-only deserialization.

The classical model uses per-channel mean, standard deviation, minimum, maximum, and observed fraction. The GRU classifies its last hidden state. The temporal CNN uses two convolutions with dilation in the second, followed by mean and max pooling. The CNN can use both temporal directions within a window whose samples all precede or coincide with the window end. Training uses class weights, seeded minibatch shuffling, AdamW, gradient clipping, and validation macro F1 with a loss tiebreak for best checkpoint and early stopping. The independent test split is evaluated after selection.

Online recognition predicts after warmup, rejects low measurement coverage, and applies a timestamp-aware exponential smoother. The raw and smoothed winning classes must agree and both confidences must pass the threshold. Class changes need a persistent candidate. If several windows become available in one update, inference uses the newest and restarts smoothing and the switch hold. A grid reset emits `unknown` immediately and clears an unlocked route. Prediction-window coverage counts scored or abstained windows and excludes grid-reset notifications. During an active repetition, the current counter receives observations and owns any completion. After its attempt finishes or resets, a qualified switch creates a fresh counter. `idle-other` and `unknown` route to no exercise counter.

## Workout analytics app

```text
Streamlit upload and settings → workout.analyze_video → process_stream
                                                          ├─ pose and counting overlays → FFmpeg → H.264 MP4
                                                          ├─ frame features → Altair and CSV
                                                          └─ rep events, summary, timings and predictions → CSV / JSON
```

`streamlit_app.py` owns widget and session state. `fitvision.workout` opens a fresh source, pose estimator, extractor, and counter per analysis. It sends the shared pipeline's decoded frames and results to the existing overlay renderers and report writers. Automatic mode loads a local Phase 4 checkpoint and uses the existing causal recognizer, repetition-aware router, and checkpoint threshold. The CLI and app share the exercise presets and counting code.

The app checks the upload size and container header, then bounds decoded frame count and elapsed media time. One scoped temporary directory contains the input, annotated video, and exports. The encoder is closed on success or stopped on failure. Once analysis exits, only in-memory UI data remains. Normal Streamlit media and upload cleanup applies when results are cleared or sessions close. The server is configured for loopback and disables Streamlit usage telemetry.

The output encodes each annotated frame once at the decoder's reported FPS, using the common fallback if unavailable. The MP4 is silent and fits within a 960-pixel bounding box. Features, repetitions, and predictions keep the original decoder-resolved timestamps. Inference latency measures the pose call. Processing FPS includes decoding, feature extraction, counting, overlays, and writes to the encoder. The separate video-analysis duration includes video and pose setup, encoding, and finalization. Checkpoint loading and report serialization sit outside that timer. A short read compared with reported frame count produces a warning. Empty poses preserve missing measures in charts and exports.

## Equipment detection

```text
Rights-cleared recordings -> frozen group plan -> sampled PNGs -> CVAT COCO
COCO + frame manifest -> validated YOLO -> data review -> train/validation stage
Pinned YOLOX-Nano -> LibreYOLO training -> validation-selected checkpoint -> ONNX
OpenCVSource -> BGR frame -> YoloXDetector -> immutable Detection records -> optional preview or JSONL
Original held-out split + frozen ONNX -> CPU metrics, confusion matrix and failure overlays
```

The separate `fitvision.equipment` entry point reuses the OpenCV source and timestamps. The detector protocol accepts one `uint8` BGR image and returns a confidence-ordered tuple of immutable records. Class IDs are 0 for dumbbell and 1 for barbell. Boxes are continuous `x1, y1, x2, y2` pixel edges in the original image, with the top-left origin. Letterboxing preserves aspect ratio and pads the bottom/right with 114. The model receives BGR NCHW float32 values in 0–255. A fixed-batch ONNX graph returns decoded `[1, anchors, 7]` rows with center/size, objectness and two conditional class scores. The adapter multiplies objectness by the top class score, clips boxes, and applies class-aware NMS. Preview draws on a copy. Confidence 0.25 and NMS IoU 0.45 are initial operating defaults.

The source plan rejects a group, source identity or complete-file fingerprint crossing splits. The audit verifies frames and YOLO files against their content hashes, rejects exact pixel duplicates, and surfaces perceptual near matches for review. Every prepared image has an explicit YOLO file. The Kaggle stage contains only training and validation images and labels. Training builds its local data YAML from that stage, transfers compatible COCO parameters into the two-class head architecture, and selects the best checkpoint by validation mAP@50:95. The evaluator separately scores the exported graph and records its file hash, manifest hash, operating thresholds, timing, and errors. [Operating protocol](docs/EQUIPMENT.md)

## Workout vision extensions

```text
Decoded frame ─┬─ Pose ── features ── V1 counter ─────────────┐
               ├─ YOLOX on scheduled frames ── tracks ─┬─────┤
               │                                       └─ wrists ── observed movement
               └─ Selfie foreground ── preview layer ────────┴─ overlays, H.264, exports
```

Every opt-in frame stage receives the original decoded frame. The segmentation effect changes preview pixels before the skeleton is drawn. Association and detection run independently of the V1 counter. The tracker distinguishes a skipped detection tick from a measured tick with no boxes. A confirmed track can be predicted and later recovered without a new ID, while trajectories mark which points have observations. Track state and IDs last for one stream. The two-pass mode uses class-aware, gated Hungarian assignment and a time-based box predictor. Greedy IoU and single-pass Kalman/Hungarian are available for comparisons.

The association adapter gates wrists and torso references by MediaPipe visibility and presence. Proximity to a dumbbell center or a bar's approximate long axis, relative motion and elapsed evidence govern the state. Predicted-only boxes do not supply held evidence. The report stores body-normalized position relative to the wrist, ipsilateral shoulder and hip. Movement uses the dominant track for each hand and gaps break the speed samples. Peak image-plane excursion and normalized hip-relative amplitude are distinct outputs. Symmetry requires separate objects. Speed variation is a coefficient of variation of the observed speed samples and is sensitive to sampling, tempo and noise. Equipment corroboration is reported separately from the V1 repetition decision.

The fusion experiment uses a widened instance of the causal V1 window buffer. Missing equipment channels preserve NaNs until train-only scaling forms explicit masks. Separate pose and equipment feature projections feed a combined GRU. Track, association and mask quality limitations propagate to the measurement report. The optional dashboard and profiling runner call the same workout backend. [V2 experiments and benchmarks](docs/V2.md)

The real-data evaluation pipeline freezes the validation score and NMS thresholds with the dataset and ONNX digests before test. The dashboard can load that validation profile explicitly and checks its model digest, resolution, runtime and thread configuration before using it. The experimental cropped-body association fallback requires visible bilateral shoulders, sufficient ipsilateral arm segments and plausible geometry. It penalizes confidence and leaves torso-dependent movement metrics missing when hips are unavailable. The released application keeps the original settings. [Real-data results](docs/REAL_VALIDATION.md)

## Phase 8 movement analysis

```text
VideoFrame + PoseResult + FrameFeatures + completed V1/V2 rep events
  -> optional coaching observer -> viewpoint, phase, findings, repetition scores
  -> optional estimated world points -> body-relative trajectories
  -> optional causal prediction timeline -> exercise, rest, transition, unknown
  -> optional multi-pose pass -> anonymous tracks -> independent counters and reports
```

`MovementCoach` consumes the shared pose and feature records downstream of the counter and keeps separate, strictly increasing timestamp state. View-dependent rules require valid geometry, persistent evidence and sufficient confidence. `WorkoutSegmenter` consumes existing automatic predictions and requires independently observed stillness to accept rest. The feedback engine is event-driven and emits eligible findings through a callback. Missing analysis values remain explicit in the versioned report. The Streamlit adapter adds one optional JSON section and leaves the existing counter and legacy exporters on their existing code paths.

`PoseEstimator` is the inference contract for MediaPipe and the optional LiteRT MoveNet adapter. MediaPipe world landmarks are extracted on request. `MediaPipeMultiPoseEstimator` uses a separate detector pass and reuses the existing IoU/Kalman association and termination rules with anonymous IDs. Each confirmed track owns its own feature extractor, counter, and optional exercise recognizer. Models and raw videos stay in ignored local paths. [Phase 8 evaluation](docs/PHASE8.md)

## Phase 9 research path

`fitvision.research` adds experimental adapters and measurements behind separate evaluation commands. Causal landmark filters and adaptive crop re-detection consume the shared timestamped pose records. Centered interpolation, Savitzky–Golay, template DTW and duration decoding consume recorded sequences offline. Existing playback and coaching paths do not import these research experiments.

The recognition study fits scaling and classifiers on fixed grouped train windows, calibrates on the validation groups, and compares historical diagnostics with new independent recordings. The corruption runner applies deterministic image impairments to matched frames and remaps spatial references for rotation. Tracking and equipment comparisons reuse the existing identity and COCO metrics. [Methods, results and promotion criteria](docs/PHASE9.md)

## Phase 10 research training and evidence

`fitvision.dataset_training` validates reviewed records, source and subject disjointness, and asset hashes. Training fits normalization, model parameters and class weights on train data. Validation selects a model and calibration chooses its confidence policy. The evaluator verifies the model, policy, dataset and calibration digests before accessing test features. Recognition uses the existing timestamped pose window contract, with logistic, boosted tree, recurrent, causal convolutional, attention and skeletal graph arms.

Equipment annotation packets retain frozen provenance and isolate model-assisted draft rectangles to training. Reviewed CVAT exports pass through the existing COCO-to-YOLO conversion and duplicate audit. The optional Kaggle matrix builds training-only resamples, exports fixed-size ONNX and checks raw PyTorch/ONNX consistency. Independent calibration and test stay on the local machine. COCO evaluation can report per-class and per-size AP on request. These research commands are separate from the app's default inference path. [Training and validation results](docs/PHASE10.md)

## Phase 11 service and deployment

```mermaid
flowchart LR
    UI[Streamlit] -->|standalone| Core[Shared workout analyzer]
    UI -->|API mode| API[FastAPI video and job endpoints]
    API --> Queue[Bounded local queue]
    API --> Registry[SHA-verified model registry]
    Queue --> Worker[Isolated per-video subprocess]
    Worker --> Core
    Worker --> Artifacts[TTL-managed reports and MP4]
    API --> Artifacts
    API --> Metrics[Prometheus metrics]
    Queue --> Metrics
    Metrics --> Grafana[Local Grafana dashboard]
```

The API streams video to server-generated paths and sets byte, pixel, frame and wall-clock limits. A supervisor runs at most the configured number of subprocesses. It owns queue state, cancellation, failure classification and download leases. The worker calls the existing pose, feature, counter, overlay and export path with optional service limits and timing. MediaPipe state is per video. Stable registry entries require signed-off evaluation gates and a matching checkpoint digest. The default model and standalone processing path are preserved. [Service contract](docs/PHASE11_API.md) · [Benchmarks and failure handling](docs/PHASE11.md)

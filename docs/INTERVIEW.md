# FitVision interview questions

1. **How is the computer vision pipeline organized?** OpenCV emits timestamped frames, MediaPipe estimates pose, and the feature extractor produces bilateral trajectories. The CLI and Streamlit reuse the counters, recognizer, and serialization code.
2. **Why use MediaPipe VIDEO mode?** It provides single-person tracking across increasing timestamps through a synchronous call. FitVision converts BGR to RGB, uses the CPU delegate, and creates fresh tracking state for each stream.
3. **What does the pose adapter expose?** It preserves BlazePose landmark indices, normalized image coordinates, relative depth, visibility, and optional presence. It drops nonfinite coordinates and emits an empty pose when detection fails.
4. **How do file and camera timestamps differ?** Files prefer decoder positions with an FPS fallback and a monotonic clamp. Webcam timestamps measure monotonic elapsed time when successful reads complete, so driver buffering can affect them.
5. **How are joint angles calculated?** For A–B–C, form unit vectors along B–A and B–C. The unsigned angle is the degree conversion of `atan2(sine magnitude, dot product)`. Missing or degenerate arms yield a missing measurement.
6. **Why convert normalized landmarks to pixels?** MediaPipe normalizes x and y against different dimensions. Multiplying by width and height before measuring angles preserves the geometry of the decoded image on a non-square frame.
7. **How are coordinates normalized for recognition?** The classifier centers aspect-correct pixels at the midpoint of both hips and divides by the median valid hip-to-shoulder length. This reduces translation and image-scale variation. Changes in viewpoint still affect projections.
8. **How does temporal smoothing work?** A per-joint EMA uses `1 − exp(−Δt/τ)` with a 150 ms default time constant, using elapsed time since the last usable observation. Larger gaps reset the state.
9. **How is angular velocity estimated?** FitVision divides the difference between consecutive valid smoothed angles by elapsed seconds. The first observation and first observation after a reset have missing velocity.
10. **How does the fixed finite-state machine count a rep?** It arms at the start endpoint, waits for departure and the opposite endpoint, then confirms the return. Minimum range, duration, and coverage gate event emission.
11. **What does hysteresis prevent?** An angle must move beyond the endpoint band by 8° before starting a phase transition. Consecutive usable samples must also sustain endpoint evidence, which reduces noise-driven transitions.
12. **How is occlusion handled?** Each joint requires three in-bounds landmarks with adequate visibility and any available presence score. A short gap pauses counting and breaks the current hold. A long gap resets an attempt.
13. **When can adaptive mode switch sides?** Auto side selection requires jointly observed overlap with compatible angles and velocities, plus a continuity check at handoff. Explicit side modes stay fixed, and bilateral mode requires both readings.
14. **What makes a cycle adaptive?** The detector observes rest, then confirms displacement and speed at onset, a reversal away from the peak, and a return to low-speed rest. It reports movement completion separately from the configured range target.
15. **Why are event end and confirmation separate?** The adaptive event uses the beginning of the sustained quiet period as its end timestamp. The event becomes available only after the hold and quality gates pass.
16. **How are causal classifier windows built?** The default window has 20 samples at 100 ms spacing and a 500 ms hop. Each grid point uses the latest available row at or before it. Values older than 150 ms are marked missing.
17. **What does logistic regression see?** It takes per-channel mean, standard deviation, minimum, maximum, and observed fraction. This compresses each window to 220 features and preserves summary statistics without explicit step order.
18. **How do the GRU and temporal CNN differ?** The GRU reads its last recurrent hidden state. The CNN applies two 1D convolutions with dilation in the second, then pools temporal means and maxima.
19. **Why did logistic regression lead?** It accepted more windows at the shared gate and also led on forced macro F1. Aggregate features may be sufficient in this pilot. The experiment did not isolate the contributions of feature representation, calibration, or sample size.
20. **What makes the evaluation subject-disjoint?** All excerpts from a participant and original workout go to one split. The MM-Fit pilot used five train, two validation, and three test participants.
21. **How does the code guard against leakage?** It rejects cross-split subject IDs, source IDs, resolved paths, and exact-content matches before windowing. Scaling uses observed training values, and the validation split selects temporal checkpoints. The checks depend on accurate source metadata.
22. **When does the recognizer abstain?** It returns `unknown` for insufficient feature coverage or a low or conflicting raw and smoothed winner. `idle-other` is a trained class. A switch also needs persistent evidence and can wait for an active rep.
23. **How is CPU performance measured and controlled?** The CLI streams frame by frame. The app uses piped H.264 encoding, and the classifier uses one PyTorch thread by default. Timers measure pose, features, counter, and classifier separately from complete analysis wall time.
24. **What does the external squat failure show?** Logistic regression accepted 11 windows but routed to `idle-other`. Confidence and correct classification are distinct, and the result limits any claim based on the single-view MM-Fit test alone.
25. **Why keep fixed counting as the default?** Across five fresh annotated clips, fixed count MAE was 0.20 reps per clip and adaptive count MAE was 0.60. Adaptive improved strict event F1 from 0.588 to 0.800 at a 700 ms tolerance. It lost cycles when rest was too short or cropped.

[Architecture](../ARCHITECTURE.md) · [Evaluation and failure cases](../WORKLOG.md)

## V2 discussion

The later release tested the same design with real training data. The pilot reached 0.088 test mAP@50 and missed all 12 dumbbells at the frozen operating point. An equipment-free squat produced 18 false equipment track IDs. Those outcomes illustrate why the application retains pose-only manual counting by default and why pipeline evaluation must cover upstream error propagation. [Real-world report](REAL_VALIDATION.md)

1. **What did the tracker comparison isolate?** Each mode received the same 48 synthetic frames and detection scores. Kalman motion plus two-pass association reduced misses and improved HOTA on that fixture. A wider detection interval improved compute cost and reduced HOTA.
2. **Why can an association remain unknown with visible wrists?** Association requires a usable torso scale and a nearby, consistently observed track. In the cropped barbell diagnostic the wrists were visible, but all eight labels lacked a body scale and the system abstained.
3. **How do you test whether equipment helps recognition?** Prepare group-disjoint matched windows, encode missing modalities explicitly, train each branch on the same cohort, select on validation, and compare combined GRU to pose GRU on held-out windows. Fixture training verifies the experiment wiring. Real paired evidence is pending.
4. **What did the ONNX benchmark establish?** Both CPU runtimes consumed the same graph. At 416 pixels ORT was faster on the tested laptop and there was small numerical drift between runtimes. The fixture graph had an untrained two-class head, so real-model accuracy determines the production choice. [V2 evidence](V2.md)

## Phase 8 discussion

- **Why keep MediaPipe?** MoveNet was faster on the same five videos, with lower landmark coverage and higher count error on three annotated excerpts. One six-angle reference was unavailable after MoveNet's visibility gating, so it gives no estimate of MoveNet angle accuracy.
- **How do timing and abstention interact?** The temporal phase model trades instantaneous responses for dwell and persistence. It matched only one of 18 approximate phase boundaries, so the smaller matched error cannot support better timing. The viewpoint heuristic also mistook some oblique footage for side view, allowing scores that should be interpreted with care.
- **What is measured in 3D and tracking?** MediaPipe supplies estimated world points transformed into torso units. Relative joint geometry survives translation and scale normalization, with depth uncertainty remaining. The real two-person diagnostic missed the partially occluded person despite zero switches. Controlled crossings provided a separate algorithm check. [Phase 8 results](PHASE8.md)

## Phase 10 research discussion

The most useful result was the disagreement between internal validation and external testing. LightGBM won on validation, while GRU led descriptively on three new productions but accepted seven of ten unsupported windows. The independent cohort had no shoulder press, and the grouped intervals emphasize how uncertain a three-production sample remains. Explain which inference failures come from keypoint misses, open-set confusion, or incomplete class support. Discuss how the tested model and calibration hashes were locked before access to test features. The detector check similarly distinguished training completion, ONNX parity and useful detection. [Phase 10 evidence](PHASE10.md)

## Phase 11 engineering discussion

Explain why independent worker processes enable cancellation and timeout isolation and how their cold-start costs show up in the benchmark. Distinguish frame-loop throughput from HTTP upload, queue, processing and download latency. For the detector, explain how the four-frame memorization probe, identical validation settings, original COCO round-trip and controlled warm-up change separated training behavior from label and decoder faults. [Phase 11 evidence](PHASE11.md)

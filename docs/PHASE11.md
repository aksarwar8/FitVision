# Phase 11 · Production engineering and training diagnostics

Phase 11 adds an opt-in local FastAPI service around the existing workout analyzer. Streamlit can submit work to it or keep processing in the existing standalone path. The standalone defaults and the v2.0.0-rc1 tag remain in place. The local API defaults to one worker and keeps per-video model state isolated.

- [API contract and examples](PHASE11_API.md) · [OpenAPI document](phase11-openapi.json)
- [Windows, Linux and Compose deployment](PHASE11_DEPLOYMENT.md)
- [Prometheus, Grafana and structured logs](PHASE11_MONITORING.md)
- [Detector training diagnosis](PHASE11_DETECTOR.md)

## System benchmark

Measured on Windows CPU using the complete 70-frame MM-Fit squat clip. Four jobs ran in each arm. The standalone path measured analysis and in-memory exports. The API path measured HTTP upload, queueing, isolated processing, polling, and downloads of the MP4, JSON and three CSVs. The listed memory is sampled peak RSS for the measured process and descendants. Only compare the numbers for this clip and machine.

| Mode | Clients / workers | p50 end-to-end | p95 end-to-end | Aggregate end-to-end FPS | Peak tree RSS |
| --- | --- | ---: | ---: | ---: | ---: |
| Standalone serial | 1 / in-process | 2.19 s | 2.71 s | 30.27 | 236.7 MiB |
| Standalone concurrent | 2 / in-process | 3.87 s | 4.74 s | 34.40 | 363.5 MiB |
| API serial | 1 / 1 | 7.53 s | 7.80 s | 9.25 | 325.8 MiB |
| API concurrent, queued | 2 / 1 | 11.51 s | 15.36 s | 9.33 | 326.5 MiB |
| API concurrent, two workers | 2 / 2 | 8.32 s | 8.94 s | 16.83 | 568.3 MiB |

All 20 jobs succeeded, counted four reps, and produced byte-identical annotated MP4 and CSV outputs across modes on this machine. The serial standalone frame loop ran at approximately 36–44 FPS. The serial API worker frame loop ran at approximately 23–27 FPS. The aggregate application throughput includes work outside the frame loop. API runs pay worker launch, cold model setup and HTTP costs. Two workers improved aggregate throughput in this run and increased peak memory substantially. The default stays at one worker. [Per-job latency, CPU time and output checks](../evaluation/results/phase11_system_benchmark.json)

## Inference experiments

- **ORT threads and caching.** With the V2 320 px detector on 24 real frames, 1/2/4 intra-op threads returned equivalent boxes and scores within the stated tolerance. Warm detect p50 values were 37.96/42.53/30.18 ms and p95 values were 46.92/57.04/59.13 ms. Reusing an initialized session avoids the roughly 337 ms median measured for cold initialization plus one detect. Reusing a preprocessed tensor is measured separately and only models a repeated-input case.
- **Detector scheduling.** On 32 real frames, every-third and motion-triggered sampling used 11 detector calls versus 32 for every-frame. Their stale-box agreement recalls at IoU 0.50 were 91.4% and 87.2% against every-frame outputs. This agreement metric does not measure detection accuracy.
- **Pose sampling and bounded decode.** Full-rate and queue-depth-two decode both processed 70 frames and emitted four identical events. Stride two counted four with changed event timings. Stride three counted zero. Production decoding stays one frame at a time with backpressure from the consumer.
- **Precision.** FP16 reduced the V2 ONNX size from 3.66 MB to 1.92 MB and retained its paired validation AP, with detector p95 increasing from 32.35 to 39.17 ms. Static INT8 QDQ used eight training frames to calibrate activations. It reduced ONNX size to 1.30 MB, lowered validation mAP@50 from 0.407 to 0.206 and increased p95 to 77.02 ms. Exported variants stay experimental.

[Optimization results](../evaluation/results/phase11_optimization.json)

## Scope and release verification

The bounded queue, process exit/cancellation, TTL cleanup, ready checks, API mode and JSON/CSV exports are implemented. Redis was considered for shared state and independent recovery. It would require durable artifact storage, worker ownership and idempotent handoff. This release is a single-supervisor local deployment that can use an in-memory queue and temporary storage. Redis throughput, multi-host recovery and authentication for independent tenants remain unevaluated.

Independent Phase 10 equipment expansion and GPU training await human-reviewed data. A controlled warm-up change recovered historical validation AP for both detector architectures. Generalization to new source groups remains open. No detector or inference optimization was promoted. [Training diagnosis](PHASE11_DETECTOR.md)

The Windows suite passed 186 tests and the dependency check. The regression clip reproduced four repetitions and all four V1 CLI exports byte for byte. The service tests cover malformed bodies, streamed overflow, experimental model opt-in, missing checkpoints, concurrent admission, cancellation, hard timeout, retry and failure status, expiry, API range downloads and real MediaPipe processing. The API-backed Streamlit smoke submitted the real clip and exposed the report download. Both Linux x86-64 images built on Docker Desktop, and the Compose smoke verified all four services, an actual 70-frame API job, a range response, a Prometheus scrape, and Grafana dashboard provisioning. Native Linux host and hosted GitHub Actions runs were not exercised locally. [V1 hashes](../evaluation/results/phase11_v1_regression.json) · [API dashboard smoke](../evaluation/results/phase11_dashboard_smoke.json) · [Compose smoke](../evaluation/results/phase11_compose_smoke.json)

## Reproduce benchmark commands

```powershell
$python = ".\.venv-v2-clean\Scripts\python.exe"
$video = "artifacts/phase4/mmfit/clips/w00-00.avi"
& $python -m evaluation.phase11_benchmark $video artifacts/phase11/benchmark-replay --count 4
& $python -m evaluation.phase11_dashboard_smoke $video artifacts/phase11/dashboard-replay.json
# With the Compose monitoring profile running:
& $python -m evaluation.phase11_deployment_smoke $video artifacts/phase11/compose-replay.json
$env:PYTHONPATH = "$env:TEMP/fitvision-phase7-deps"
& $python -m evaluation.phase11_optimization $video artifacts/real-validation/real-yolox-nano/equipment.onnx artifacts/real-validation/training-package artifacts/phase11/optimization-replay --interval-video artifacts/phase10/tracking.avi
& $python -m pytest -q
& $python -m pip check
```

Use the setup and model links in the earlier reports to reconstruct ignored video and checkpoint paths. The tests and Linux image build use a public MediaPipe checkpoint. Historical detector inputs remain separate from public CI. [Phase 10 data handoff](PHASE10.md#reproduce-on-windows)

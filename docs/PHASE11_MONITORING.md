# Local observability

The API logs JSON events through the Uvicorn logger. `http_request` records the request ID, method, route template, status and handler wall time. `job_started` and `job_finished` share the request and job IDs and record state, reason, frames, launch attempts, queue wait, worker wall time and sampled resources. No request body, original upload name, checkpoint path or bearer secret is logged. Request IDs supplied by clients are accepted only when they match the documented safe character set.

Use `curl http://127.0.0.1:8000/metrics` for a local scrape or start the optional Compose profile.

```bash
docker compose --profile monitoring up -d
docker compose logs -f backend
```

Prometheus is exposed on `http://127.0.0.1:9090` and Grafana on `http://127.0.0.1:3000`. The provisioned **FitVision operations** dashboard uses anonymous viewer access on loopback. The supplied scrape file targets the local token-free service. If bearer authentication is enabled, mount a private token file and add `authorization.type: Bearer` and `authorization.credentials_file` to the Prometheus job. Keep ports on loopback and use an authenticated reverse proxy if exposing dashboards.

| Metric family | Interpretation |
| --- | --- |
| `fitvision_queue_depth`, `fitvision_active_jobs` | Committed waiting jobs and running job slots |
| `fitvision_jobs_total{state}`, `fitvision_launch_retries_total` | Terminal outcomes and failed-launch retries |
| `fitvision_job_queue_seconds`, `fitvision_job_processing_seconds` | Admission wait and worker wall time including process/model start |
| `fitvision_job_frame_loop_fps` | Completed job frame-loop FPS, excluding HTTP and queue time |
| `fitvision_stage_seconds{stage}` | Completed job totals or one-time latencies for fixed stage names |
| `fitvision_host_cpu_percent`, `fitvision_api_rss_bytes` | System/namespace CPU metric and API supervisor RSS at scrape time |
| `fitvision_job_child_peak_rss_bytes`, `fitvision_worker_cpu_seconds_total` | Sampled worker and encoder resources for completed successful jobs |
| `fitvision_frames_total{coverage}`, `fitvision_landmarks_total{coverage}` | Frames with or without pose and confidence-filtered primary landmark slots |
| `fitvision_recognition_predictions_total{decision}`, `fitvision_prediction_confidence` | Automatic recognition windows by accepted or abstained outcome and confidence distribution |

Prometheus metrics reset on API restart. Sparse confidence samples from manual exercise jobs are expected because recognition runs only in automatic mode. A rising queue and increasing wait indicate saturation. Compare with process RSS and worker time before increasing the worker count. Treat landmark coverage and abstention as pipeline observability rather than ground-truth accuracy.

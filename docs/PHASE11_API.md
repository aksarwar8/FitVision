# FitVision analysis API v1

The service exposes Swagger UI at `/docs`, ReDoc at `/redoc` and the live schema at `/openapi.json`. The repository includes the [generated OpenAPI schema](phase11-openapi.json). The default bind address is `127.0.0.1:8000`.

| Method and path | Purpose |
| --- | --- |
| GET `/healthz` | Supervisor liveness |
| GET `/readyz` | Running supervisor, writable startup storage and matching default pose checkpoint |
| GET `/v1/config` | Effective input, queue, retention and resource limits |
| GET `/v1/models` | Registered model IDs, hashes, status, evaluation and current availability |
| POST `/v1/jobs` | Stream binary video and enqueue analysis, returns HTTP 202 and a Location |
| GET `/v1/jobs/{id}` | State, progress, attempts, sampled resource use and available artifacts |
| DELETE `/v1/jobs/{id}` | Cancel queued or running work; terminal job state is returned unchanged |
| GET `/v1/jobs/{id}/artifacts/{artifact}` | Download MP4, report or CSV using a fixed artifact name |
| GET `/metrics` | Prometheus scrape endpoint |

Send the video as the request body with `application/octet-stream` or `video/*`. The query `extension` identifies its container and must agree with the bytes. Supported values are `avi`, `mp4`, `webm`, `mkv`, `mov` and `m4v`. Default exercise is squat and default counting is fixed. Supported exercises are squat, bicep-curl and shoulder-press. Automatic recognition takes `exercise=auto`, a registered `recognition_model` and `allow_experimental=true`. The route also accepts `pose_model`, `equipment_model`, `coaching`, `estimated_3d`, `people`, `movement_details` and `detection_interval`. All model input identifiers come from the operator-controlled registry.

```powershell
$base = "http://127.0.0.1:8000"
curl.exe -fsS "$base/readyz"
$job = curl.exe -fsS -H "Content-Type: application/octet-stream" -H "X-Request-ID: workout-demo" --data-binary "@artifacts/phase4/mmfit/clips/w00-00.avi" "$base/v1/jobs?extension=avi&exercise=squat&coaching=true" | ConvertFrom-Json
$path = "$base/v1/jobs/$($job.id)"
Invoke-RestMethod $path
# Once state is succeeded:
curl.exe -fsS "$path/artifacts/report" -o workout-report.json
curl.exe -fsS "$path/artifacts/video" -o workout-annotated.mp4
# To cancel pending work:
curl.exe -fsS -X DELETE $path
```

States are queued, running, cancelling, succeeded, failed, cancelled and timed_out. Progress is updated as frames are processed; the total may be unknown until the decoder reports it. Retry policy covers a failed worker launch up to the configured cap. Failed or timed-out analysis ends with a stable reason code. Upload header checks happen synchronously and stream decoding happens in the job. A file with a plausible header and unreadable video can receive 202 and subsequently fail. Early decoder termination is reported via the existing incomplete-video indicator when frame metadata permits it.

Status 413 indicates an upload-byte limit. Status 415 indicates a media-type mismatch. Status 422 covers invalid fields or container headers. Status 429 indicates queue or retention backpressure and includes Retry-After. Status 503 indicates an unavailable checkpoint or supervisor. Artifact requests before success return 409; expired jobs and missing artifacts return 404. Partial MP4 HTTP range reads are supported. Every response carries an X-Request-ID and a no-store cache policy.

Success outputs include `report`, `video`, `summary`, `repetitions` and `features` with optional `tracks` and `movement`. Reports contain session totals, repetition events, processing timing, optional automatic predictions, optional movement analysis and added service telemetry. Raw video and derived artifacts expire according to the service TTL. A running artifact download has a lease so cleanup does not remove its file.

With `FITVISION_API_TOKEN` set, include `Authorization: Bearer <token>` on jobs, metadata and metrics. Health and readiness remain available locally. Individual job IDs and the shared token are designed for a trusted single-user or single-operator deployment.

```powershell
python -m fitvision.service.openapi artifacts/openapi.json
```

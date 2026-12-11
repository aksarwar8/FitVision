# Local deployment

## Windows

Use the existing environment, or prepare one with the Windows commands in [README](../README.md). Install the API dependencies with the application dependencies. The official pose task is fetched by the helper and checked by SHA-256.

```powershell
$python = ".\.venv-v2-clean\Scripts\python.exe"
& $python -m pip install -r requirements-app-windows.txt -r requirements-api.txt
& $python -m fitvision.service.assets models/pose_landmarker_lite.task
& $python -m fitvision.service
```

Open a second PowerShell for the dashboard.

```powershell
$env:FITVISION_API_URL = "http://127.0.0.1:8000"
& ".\.venv-v2-clean\Scripts\python.exe" -m streamlit run streamlit_app.py
```

Clear the variable or turn off **API-backed processing** to use standalone mode. Install SciPy for anonymous person tracking, ONNX Runtime for optional equipment, and the existing recognition dependency set for automatic recognition. Select a digest-verified registered checkpoint and explicitly opt in where the model is experimental.

## Linux and Docker Desktop

From the same checkout, acquire the official pose task using Python if needed. On Debian-based systems a native install also needs Python 3.11, OpenCV system libraries and libportaudio. The image declares those dependencies and an FFmpeg wheel for rendering. The multistage Dockerfile provides CPU backend and dashboard targets with non-root users, read-only application filesystems and loopback port mappings.

```bash
python -m fitvision.service.assets models/pose_landmarker_lite.task
docker compose --profile monitoring config --quiet
docker compose build backend dashboard
docker compose up -d --wait
curl -fsS http://127.0.0.1:8000/readyz
```

Open the dashboard at `http://127.0.0.1:8501`. Compose configures its API origin on the internal network. Optional monitoring is started with `docker compose --profile monitoring up -d`. Run `docker compose --profile monitoring down` to stop the stack. The named API spool volume is retained unless explicitly removed. Production images omit raw videos, data inventories, checkpoints, private artifacts and secrets. Models are mounted read-only under `/models`.

## Configuration

| Environment variable | Default or meaning |
| --- | --- |
| `FITVISION_API_URL` | Optional Streamlit backend origin; unset uses standalone mode |
| `FITVISION_API_STORAGE` | Dedicated supervisor storage under the OS temporary directory; Compose uses `/var/lib/fitvision` |
| `FITVISION_API_REGISTRY` | Optional operator-owned registry JSON path |
| `FITVISION_POSE_MODEL` | `models/pose_landmarker_lite.task`; container uses `/models/pose_landmarker_lite.task` |
| `FITVISION_RECOGNITION_MODEL`, `FITVISION_EQUIPMENT_MODEL` | Installed optional checkpoints, accepted only at the registered digests |
| `FITVISION_API_TOKEN` | Optional ASCII shared bearer secret, minimum 24 characters |
| `FITVISION_API_ORIGINS` | Explicit comma-separated browser CORS origins, empty by default |
| `FITVISION_API_WORKERS`, `FITVISION_API_WAITING`, `FITVISION_API_RETAINED` | 1 active, 3 waiting, 32 total admitted records retained |
| `FITVISION_API_TIMEOUT_S`, `FITVISION_API_UPLOAD_TIMEOUT_S`, `FITVISION_API_TTL_S` | 180 seconds worker deadline, 30 seconds upload deadline, 3600 seconds retention |
| `FITVISION_API_UPLOAD_BYTES`, `FITVISION_API_ARTIFACT_BYTES` | 75 MiB input and 128 MiB retained output per job by default |
| `FITVISION_API_MAX_PIXELS`, `FITVISION_API_MAX_FRAMES`, `FITVISION_API_DURATION_MS` | 2,073,600 pixels, 6,000 frames and 180,000 ms |
| `FITVISION_API_CV_THREADS`, `FITVISION_API_WORKER_RSS_BYTES` | Two OpenCV threads per worker and a sampled 1 GiB resident memory ceiling |
| `FITVISION_API_LAUNCH_RETRIES` | One retry for a failed subprocess launch |

Allocate several GiB for the image layers, spool and retained results. The default policy can retain about 4 GiB of completed output at the configured per-job maximum, plus live job input and encoder intermediates. Apply a filesystem quota or smaller runtime limits when disk capacity is constrained. Each analyzer decodes sequentially instead of keeping a queue of raw video frames. An external supervisor terminates timed-out or cancelled worker processes. The RSS guard is sampled; the Compose memory limit is a separate ceiling. The browser remains subject to its client timeout and network policies.

Use one ASGI supervisor per storage directory. The local queue is in memory and queued jobs are lost if the service restarts. The worker subprocess boundary provides cancellation and timeout isolation. The supervisor removes inputs and partial files on terminal state, expires results after TTL, and sweeps old service-owned crash directories on startup. Run the service under a dedicated OS account and mount private storage. The optional shared bearer token is intended for trusted operators. Public or multi-tenant deployment would need TLS, tenant-scoped authorization, request rate limits, durable storage, and a separately evaluated decoder isolation policy.

## Registry and experiments

A custom registry JSON has `schema: 1`, `default_pose` and a `models` list. Entries supply an ID, kind, version, status, local path, checkpoint SHA-256, source URL, license, configuration, evaluation and named promotion gates. Paths resolve relative to the registry file. Stable entries require evaluation evidence and all named gates to pass. The default must be a stable pose model. Models are verified on selection and again in the job. See the [Phase 10 promotion gates](../evaluation/results/phase10_promotion_policy.json) for independent accuracy and latency criteria.

The experiment tracker writes local JSON linked to a Git commit, canonical worktree status, input configuration, run report, dependency versions and checkpoint digests. Tracking uses small offline JSON artifacts for the current single-workstation model. MLflow would add a service and artifact backend without improving the local provenance proof.

```powershell
python -m evaluation.phase11_experiments artifacts/phase11/detector-warmup/fit/run.json evaluation/results/phase11_detector_warmup.json artifacts/phase11/warmup-experiment.json --checkpoint artifacts/phase11/detector-warmup/fit/equipment.onnx
```

# Two-minute FitVision demo

## Phase 8 movement demo

Launch `python -m streamlit run streamlit_app.py` from the repository root. Upload `artifacts/phase31/bodyweight-squat-eval.avi`, keep **Squat** and **Fixed**, and expand **Experimental movement analysis**. Enable **Movement coaching**, **Estimated 3D trajectories**, and optionally **Anonymous multi-person tracks**. Analyze the clip and inspect the time-aligned phase and view charts, score components, estimated wrist/knee trajectories, and movement JSON download. When anonymous tracks are enabled, choose a person in **Anonymous target for movement report**. The real smoke test detected one repetition and returned 68 estimated 3D frames. The side squat was released by Danielflefil under CC BY-SA 4.0. [Source](https://commons.wikimedia.org/wiki/File:Bodyweight_Squats.gif) · [Verified scope](PHASE8.md)

For text feedback on a file or webcam, use `python -m fitvision.coach_cli --video artifacts/phase31/bodyweight-squat-eval.avi --exercise squat --report artifacts/phase8/movement-demo.json`, or substitute `--camera 0` for `--video …`. `--audio` plays local Windows cues when a finding passes the evidence and cooldown gates. Feedback can be empty for a valid clip.

## V2 research release captures

The local captures `artifacts/real-validation/demo-release/workout-vision.png` and `movement-report.png` show the actual Streamlit run on the Your Move barbell squat. The optional panel displays the research model's predictions, including false positives. Use the standard demo below for the fixed-count workflow. Your Move provides the workout video under CC BY-SA 4.0. FitVision adds the overlays and charts. [Original source](https://commons.wikimedia.org/wiki/File:Barbell_back_squat_exercise_demonstration.webm) · [Real-data limitations](REAL_VALIDATION.md)

```powershell
$python = ".\.venv-v2-clean\Scripts\python.exe"
& $python -m pip install playwright
& $python -m playwright install chromium
$root = "artifacts/real-validation"
& $python -m evaluation.capture_release_demo "$root/sources/yourmove-squat.webm" "$root/demo-repro" --equipment "$root/real-yolox-nano/equipment.onnx" --profile "$root/validation-selection.json"
```

To launch interactively, run `python -m streamlit run streamlit_app.py` from the repository root. For the trained preview, set `FITVISION_EQUIPMENT_MODEL` to the graph, `FITVISION_EQUIPMENT_SIZE=320`, `FITVISION_EQUIPMENT_BACKEND=ort`, `FITVISION_EQUIPMENT_THREADS=2`, and `FITVISION_EQUIPMENT_SELECTION` to the matching validation selection before launching.

## Prepare before the demo

Complete [Windows setup and the pose model download](../README.md#windows-setup) first. From the FitVision root, download the seven-second public squat clip and launch the dashboard.

```powershell
$python = ".\.venv\Scripts\python.exe"
New-Item -ItemType Directory -Force artifacts | Out-Null
curl.exe -fLsS -A "FitVision/0.1 (portfolio demo)" -o artifacts/squat.webm https://upload.wikimedia.org/wikipedia/commons/5/5c/Squat_-_exercise_demonstration_video.webm
Get-FileHash artifacts/squat.webm -Algorithm SHA256
& $python -m streamlit run streamlit_app.py
```

The expected SHA-256 is `2440985661c3533a4ce78472b0f4577dbdf023aff3f8f9a225bbb5ff8071b1e9`. Open `http://127.0.0.1:8501`. For the automatic segment, complete [checkpoint training](../README.md#automatic-exercise-recognition) before launch and use the default local `logistic.pt`. Keep the MM-Fit excerpt and GRU checkpoint handy for an optional positive routing example. Training and downloads are setup, outside the two-minute walkthrough.

## Walkthrough

| Time | Show | What to look for |
| --- | --- | --- |
| 0:00–0:25 | Upload `artifacts/squat.webm`, choose **Squat** and **Fixed**, then select **Analyze video**. | The verified run emitted one fixed event on the public clip. The clip has two annotated movements. |
| 0:25–0:55 | Play and seek the annotated video, then switch from **Hip** to **Knee**. | The skeleton and count follow the clip. Compare left and right angle and angular-velocity traces. Gaps reflect unavailable measurements. |
| 0:55–1:20 | Open **Repetition details** and take a look at the session cards. | Point out duration, observed range, and primary-angle coverage. The count and movement timing depend on the available landmarks and the selected counter. |
| 1:20–1:50 | Choose **Automatic recognition (experimental)** and rerun with the logistic checkpoint. | This external squat was routed to `idle-other` and produced zero events despite 11 accepted windows. The classifier's held-out pilot used three people and one reference view. |
| 1:50–2:00 | Download **Session CSV**, **Repetitions CSV**, **Joint features CSV**, and **Report JSON**. | The JSON includes session totals, completed events, and automatic prediction and routing records. |

For a positive in-domain smoke check, restart Streamlit with `$env:FITVISION_RECOGNITION_MODEL = "artifacts/phase4/models/gru.pt"` and upload `artifacts/phase4/mmfit/clips/w00-00.avi`. Manual fixed mode emitted four events. Automatic fixed mode routed to squat at 2.9 seconds and emitted two. The initial window and route hold consumed part of the clip.

The Phase 10 dashboard smoke used a fresh public-domain DVIDS clip with three visible participants. It verified upload, anonymous target selection, estimated world trajectories and access to the structured movement report. Use the CLI and dashboard commands above with the existing models. [Phase 10 reproduction and source attribution](PHASE10.md#reproduce-on-windows)

The public squat is by FitnessScape under CC BY 3.0. The optional MM-Fit clip is by David Strömbäck, Sangxia Huang, and Valentin Radu under CC BY 4.0. The reproducibility script shortens and down-samples the MM-Fit source, and FitVision adds overlays to playback. [FitnessScape source](https://commons.wikimedia.org/wiki/File:Squat_-_exercise_demonstration_video.webm) · [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) · [MM-Fit source](https://zenodo.org/records/7672767) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

## Optional V2 controls

After the baseline demo, open **Optional vision and movement** and enable **Movement tempo and consistency**. The same repetition events now also show concentric and eccentric durations. If the pinned Selfie model is installed, select **Human foreground → Overlay** and rerun to see person-mask coverage. Equipment-assisted analysis requires a trained local FitVision checkpoint. Use the sparse association diagnostics and synthetic tracker comparison to demonstrate the engineering before real equipment weights are available. [V2 setup and evaluation](V2.md)

## Backend demo

Start the API with `python -m fitvision.service`, then set `FITVISION_API_URL=http://127.0.0.1:8000` in the dashboard environment before launching Streamlit. Upload the same MM-Fit clip in API-backed mode. The dashboard shows progress and cancellation; a completed job exposes the annotated video and structured reports. [Exact startup commands](PHASE11_DEPLOYMENT.md)

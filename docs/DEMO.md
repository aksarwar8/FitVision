# Two-minute FitVision demo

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

The public squat is by FitnessScape under CC BY 3.0. The optional MM-Fit clip is by David Strömbäck, Sangxia Huang, and Valentin Radu under CC BY 4.0. The reproducibility script shortens and down-samples the MM-Fit source, and FitVision adds overlays to playback. [FitnessScape source](https://commons.wikimedia.org/wiki/File:Squat_-_exercise_demonstration_video.webm) · [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) · [MM-Fit source](https://zenodo.org/records/7672767) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

## Optional V2 controls

After the baseline demo, open **Optional vision and movement** and enable **Movement tempo and consistency**. The same repetition events now also show concentric and eccentric durations. If the pinned Selfie model is installed, select **Human foreground → Overlay** and rerun to see person-mask coverage. Equipment-assisted analysis requires a trained local FitVision checkpoint. Use the sparse association diagnostics and synthetic tracker comparison to demonstrate the engineering before real equipment weights are available. [V2 setup and evaluation](V2.md)

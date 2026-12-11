"""Local FitVision dashboard. Launch with streamlit run streamlit_app.py."""

import logging
import os
from importlib.util import find_spec
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from fitvision.exercises import PROFILES
from fitvision.features import JOINT_TYPES
from fitvision.workout import MAX_UPLOAD_MB, VIDEO_EXTENSIONS, WorkoutAnalysis, WorkoutError, analyze_video
from fitvision.workout_phase8 import Phase8Options
from fitvision.workout_v2 import V2Options
from phase8_dashboard import render_phase8

LOGGER = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parent
EXERCISES = {
    "squat": "Squat",
    "bicep-curl": "Bicep curl",
    "shoulder-press": "Shoulder press",
    "auto": "Automatic recognition (experimental)",
}
COUNTERS = {"fixed": "Fixed", "adaptive": "Adaptive (experimental)"}


def _metric(value, format_spec: str, suffix: str = "") -> str:
    return "—" if value is None else f"{value:{format_spec}}{suffix}"


def _chart(data: pd.DataFrame, field: str, title: str, key: str) -> None:
    chart = (
        alt.Chart(data)
        .mark_line(invalid="break-paths-show-domains")
        .encode(
            x=alt.X("time:Q", title="Video time (s)", scale=alt.Scale(zero=False)),
            y=alt.Y(f"{field}:Q", title=title, scale=alt.Scale(zero=False)),
            color=alt.Color("side:N", title=None, scale=alt.Scale(
                domain=["Left", "Right"], range=["#00796C", "#B45309"]
            ), legend=alt.Legend(orient="top")),
            tooltip=[alt.Tooltip("time:Q", title="Time (s)", format=".2f"), alt.Tooltip("side:N", title="Side"),
                     alt.Tooltip(f"{field}:Q", title=title, format=".1f")],
        )
        .properties(height=156)
        .interactive(bind_y=False)
    )
    st.altair_chart(chart, key=key, width="stretch")


def _render_result(result: WorkoutAnalysis) -> None:
    summary, metrics = result.summary, result.metrics
    st.subheader("Session overview", anchor=False)
    st.caption(
        f"{EXERCISES[result.exercise]} · {COUNTERS[result.counting]} counting · "
        f"{metrics.frames_with_pose:,} of {metrics.frames:,} frames with pose"
    )
    cards = st.columns(4)
    cards[0].metric("Total repetitions", summary.repetitions)
    mean_seconds = summary.mean_rep_duration_ms / 1000 if summary.mean_rep_duration_ms is not None else None
    cards[1].metric("Mean rep duration", _metric(mean_seconds, ".2f", " s"))
    cards[2].metric("Mean range of motion", _metric(summary.mean_range_of_motion_deg, ".1f", "°"))
    cards[3].metric("Measurement coverage", _metric(summary.measurement_coverage, ".0%"),
                    help="Fraction of frames with a usable primary angle from the counting pipeline.")

    if result.incomplete_video:
        st.warning("Decoding ended before the reported frame count. The report covers the frames that were read.")
    if metrics.frames_with_pose == 0:
        st.warning("No poses were detected. The processed video and reports are available, with missing measurements.")
    elif summary.measurement_coverage == 0:
        st.warning("No usable primary joint measurements were available for the selected counting mode.")
    if result.exercise == "auto":
        st.caption(
            f"Final route · {summary.routed_label}  |  Classification coverage · "
            f"{_metric(summary.classification_coverage, '.0%')}"
        )

    video_column, chart_column = st.columns([1.16, 1], gap="large")
    with video_column:
        st.subheader("Processed video", anchor=False)
        st.video(result.video, format="video/mp4")
        st.caption(
            f"{metrics.processing_fps:.1f} processing FPS · "
            f"{metrics.mean_inference_ms:.1f} ms mean / "
            f"{metrics.inference_max_ns / 1_000_000:.1f} ms max pose inference · "
            f"{result.elapsed_s:.1f} s video analysis"
        )
    with chart_column:
        st.subheader("Joint trajectories", anchor=False)
        result_exercise = summary.routed_label if result.exercise == "auto" else result.exercise
        profile = PROFILES.get(result_exercise)
        primary_joint = profile.primary_joint if profile is not None else "hip"
        joint = st.selectbox("Joint", JOINT_TYPES, index=JOINT_TYPES.index(primary_joint),
                             format_func=str.capitalize)
        rows = []
        for frame in result.features:
            for side in ("left", "right"):
                measurement = frame.joints[f"{side}_{joint}"]
                rows.append({"time": frame.timestamp_ms / 1000, "side": side.capitalize(),
                             "angle": measurement.smoothed_deg, "velocity": measurement.velocity_deg_s})
        chart_data = pd.DataFrame(rows)
        if chart_data["angle"].notna().any():
            with alt.data_transformers.enable("default", max_rows=None):
                _chart(chart_data, "angle", "Angle (°)", "angle_chart")
                if chart_data["velocity"].notna().any():
                    _chart(chart_data, "velocity", "Angular velocity (°/s)", "velocity_chart")
                else:
                    st.info("No angular-velocity measurements for this joint.")
            paired = [frame.asymmetry_deg[joint] for frame in result.features
                      if frame.asymmetry_deg[joint] is not None]
            if paired:
                st.caption(f"Mean absolute left–right difference · {sum(paired) / len(paired):.1f}° "
                           f"across {len(paired):,} paired samples")
        else:
            st.info("No measured angles for this joint.")

    st.subheader("Repetition details", anchor=False)
    if result.repetitions:
        rows = [
            {
                "Rep": rep.repetition, "Exercise": EXERCISES[rep.exercise], "Side": rep.measurement_side,
                "Start (s)": rep.start_ms / 1000, "Duration (s)": rep.duration_ms / 1000,
                "Primary joint": rep.primary_joint, "Primary min (°)": rep.min_angle_deg,
                "Primary max (°)": rep.max_angle_deg, "Range of motion (°)": rep.range_of_motion_deg,
                "Secondary joint": rep.secondary_joint, "Secondary min (°)": rep.secondary_min_deg,
                "Secondary max (°)": rep.secondary_max_deg, "Asymmetry (°)": rep.mean_asymmetry_deg,
                "Coverage": rep.measurement_coverage * 100,
            }
            for rep in result.repetitions
        ]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", column_config={
            "Coverage": st.column_config.NumberColumn("Coverage", format="%.0f%%"),
        })
    else:
        st.info("No completed repetitions were recorded for this analysis.")
    if summary.unfinished_attempt:
        st.caption("A movement attempt was still open at the end of the clip.")
    if result.v2 is not None:
        _render_vision_extensions(result)

    st.subheader("Download reports", anchor=False)
    downloads = st.columns(4)
    for column, (label, data, filename, mime) in zip(downloads, (
        ("Session CSV", result.summary_csv, "fitvision-session.csv", "text/csv"),
        ("Repetitions CSV", result.repetitions_csv, "fitvision-repetitions.csv", "text/csv"),
        ("Joint features CSV", result.features_csv, "fitvision-features.csv", "text/csv"),
        ("Report JSON", result.report_json, "fitvision-report.json", "application/json"),
    ), strict=True):
        column.download_button(label, data, filename, mime, on_click="ignore", width="stretch")


def _render_vision_extensions(result: WorkoutAnalysis) -> None:
    extension = result.v2
    report = extension.report
    st.subheader("Movement and vision details", anchor=False)
    mode = report["mode"].capitalize()
    full_fps = result.metrics.frames / result.elapsed_s if result.elapsed_s else 0
    st.caption(f"{mode} · {full_fps:.1f} analysis FPS")
    movements = report["repetition_movement"]
    if movements:
        st.dataframe(pd.DataFrame([{
            "Exercise": EXERCISES[row["exercise"]], "Rep": row["repetition"],
            "Concentric (s)": row["concentric_ms"] / 1000, "Eccentric (s)": row["eccentric_ms"] / 1000,
            "Tempo (s)": row["total_ms"] / 1000, "Equipment evidence": row["equipment_evidence"],
            "Left equipment coverage": row["left"]["coverage"], "Right equipment coverage": row["right"]["coverage"],
            "Amplitude symmetry": row["amplitude_symmetry"],
        } for row in movements]), hide_index=True, width="stretch")
        consistency = [{"exercise": EXERCISES[name], **row}
                       for name, row in report["movement_consistency"].items()]
        st.dataframe(pd.DataFrame(consistency), hide_index=True, width="stretch")
    if report["tracks"]:
        rows = pd.DataFrame(report["tracks"])
        tracks = rows[rows["observed"]].copy()
        if not tracks.empty:
            tracks["time_s"] = tracks["timestamp_ms"] / 1000
            with alt.data_transformers.enable("default", max_rows=None):
                st.altair_chart(alt.Chart(tracks).mark_point(filled=True, size=16).encode(
                    x=alt.X("time_s:Q", title="Time (s)"),
                    y=alt.Y("center_y_px:Q", title="Equipment center Y (pixels)", scale=alt.Scale(reverse=True)),
                    color=alt.Color("track_id:N", title="Track ID"),
                    tooltip=["label:N", "track_id:N", "center_x_px:Q", "center_y_px:Q", "last_detection_score:Q"],
                ).interactive(), width="stretch")
        st.download_button("Equipment tracks CSV", extension.tracks_csv, "fitvision-equipment-tracks.csv",
                           "text/csv", on_click="ignore")
    elif mode == "Equipment-assisted":
        st.warning("No confirmed equipment tracks were available for this clip.")
    if mode == "Equipment-assisted" and movements and all(
        row["equipment_evidence"] == "insufficient" for row in movements
    ):
        st.warning("Observed wrist and equipment coverage was insufficient for repetition verification.")
    if report["foreground"]:
        masks = pd.DataFrame(report["foreground"])
        confidence = masks["mean_person_confidence"].dropna()
        st.caption(f"Mean foreground area {masks['foreground_coverage'].mean():.1%} · "
                   f"{len(confidence)}/{len(masks)} frames with foreground above threshold"
                   + (f" · mean foreground score {confidence.mean():.2f}" if not confidence.empty else ""))
    timing = [{"Stage": name, **data} for name, data in report["timing"].items() if isinstance(data, dict)]
    if timing:
        st.dataframe(pd.DataFrame(timing), hide_index=True, width="stretch")
    if movements:
        st.download_button("Movement CSV", extension.movement_csv, "fitvision-movement.csv",
                           "text/csv", on_click="ignore")


def main() -> None:
    st.set_page_config(page_title="FitVision · Workout analytics", layout="wide",
                       initial_sidebar_state="expanded")
    st.title("FitVision", anchor=False)
    st.markdown("Review workout videos with pose overlays, repetition counts, and joint trajectories.")
    backend = os.getenv("FITVISION_API_URL")
    if backend and st.sidebar.toggle("API-backed processing", value=True):
        from api_dashboard import render_backend

        render_backend(backend, EXERCISES, COUNTERS, VIDEO_EXTENSIONS, MAX_UPLOAD_MB)
        return
    pose_model = Path(os.getenv("FITVISION_POSE_MODEL", ROOT / "models/pose_landmarker_lite.task"))
    recognition_model = Path(os.getenv("FITVISION_RECOGNITION_MODEL", ROOT / "artifacts/phase4/models/logistic.pt"))
    equipment_model = Path(os.getenv("FITVISION_EQUIPMENT_MODEL", ROOT / "models/equipment.onnx"))
    equipment_selection = os.getenv("FITVISION_EQUIPMENT_SELECTION")
    segmentation_model = Path(os.getenv("FITVISION_SEGMENTATION_MODEL", ROOT / "models/selfie_segmenter_landscape.tflite"))
    generation = st.session_state.get("upload_generation", 0)

    with st.sidebar:
        st.header("Workout setup", anchor=False)
        upload = st.file_uploader("Recorded video", type=VIDEO_EXTENSIONS, max_upload_size=MAX_UPLOAD_MB,
                                  key=f"video_upload_{generation}", help="Clips under 3 minutes and up to 6,000 frames.")
        exercise = st.selectbox("Exercise", EXERCISES, format_func=EXERCISES.__getitem__, key="exercise")
        counting = st.selectbox("Repetition counter", COUNTERS, format_func=COUNTERS.__getitem__, key="counting")
        with st.expander("Optional vision and movement"):
            details = st.checkbox("Movement tempo and consistency")
            equipment_ready = equipment_model.is_file() and find_spec("scipy") is not None
            equipment = st.checkbox("Equipment-assisted analysis", disabled=not equipment_ready)
            if not equipment_ready:
                st.caption("Equipment-assisted analysis requires a trained FitVision ONNX checkpoint and SciPy.")
            segmentation = st.selectbox("Human foreground", ("Off", "Overlay", "Suppress background"),
                                        disabled=not segmentation_model.is_file())
            if not segmentation_model.is_file():
                st.caption("Enable foreground by installing the local Selfie segmenter.")
            interval = st.number_input("Detect every N frames", 1, 15, 1, disabled=not equipment)
        options = V2Options(
            equipment_model=equipment_model if equipment and equipment_ready else None,
            segmentation_model=segmentation_model if segmentation != "Off" and segmentation_model.is_file() else None,
            segmentation_mode="suppress" if segmentation == "Suppress background" else "overlay",
            model_size=int(os.getenv("FITVISION_EQUIPMENT_SIZE", "416")) if equipment else 416,
            backend=os.getenv("FITVISION_EQUIPMENT_BACKEND", "opencv") if equipment else "opencv",
            runtime_threads=int(os.getenv("FITVISION_EQUIPMENT_THREADS", "1")) if equipment else 1,
            equipment_selection=Path(equipment_selection) if equipment and equipment_selection else None,
            detection_interval=int(interval), motion_details=details,
        )
        with st.expander("Experimental movement analysis"):
            coaching = st.checkbox("Movement coaching")
            estimated_3d = st.checkbox("Estimated 3D trajectories")
            people = st.checkbox("Anonymous multi-person tracks", disabled=find_spec("scipy") is None)
            feedback_audio = st.checkbox("Generate audible feedback cues", disabled=not coaching)
        phase8 = Phase8Options(coaching, estimated_3d, people, coaching and feedback_audio)
        ready = pose_model.is_file() and (exercise != "auto" or recognition_model.is_file())
        if not pose_model.is_file():
            st.warning("Pose model missing. Follow the model setup in README.md.")
        elif exercise == "auto" and not recognition_model.is_file():
            st.warning("Automatic recognition requires a local Phase 4 checkpoint. See README.md.")
        analyze = st.button("Analyze video", type="primary", disabled=upload is None or not ready, width="stretch")
        if st.button("Clear session", disabled=upload is None, width="stretch"):
            st.session_state.pop("analysis", None)
            st.session_state.pop("analysis_upload", None)
            st.session_state.pop("vision_options", None)
            st.session_state.pop("movement_options", None)
            st.session_state["upload_generation"] = generation + 1
            st.rerun()
        st.caption("Videos stay on this computer. Temporary files are removed after analysis.")

    upload_id = upload.file_id if upload is not None else None
    if st.session_state.get("analysis_upload") != upload_id:
        st.session_state.pop("analysis", None)
        st.session_state["analysis_upload"] = upload_id
    if analyze:
        st.session_state.pop("analysis", None)
        progress = st.progress(0, text="Opening video")

        def update(processed: int, reported: int | None) -> None:
            fraction = min(processed / reported, 0.99) if reported else 0
            progress.progress(fraction, text=f"Analyzing video · {processed:,} frames")

        try:
            with upload.getbuffer() as data:
                st.session_state["analysis"] = analyze_video(
                    data, Path(upload.name).suffix.lstrip(".").lower(), exercise, counting, pose_model,
                    recognition_model, update, **({"options": options} if options.enabled else {}),
                    **({"phase8": phase8} if phase8.enabled else {}),
                )
                st.session_state["vision_options"] = options
                st.session_state["movement_options"] = phase8
        except WorkoutError as exc:
            st.error(str(exc))
        except Exception:
            LOGGER.exception("Workout analysis failed")
            st.error("Analysis failed. Check the local video and model setup or try a shorter clip.")
        finally:
            progress.empty()

    result = st.session_state.get("analysis")
    if result is not None:
        if ((exercise, counting) != (result.exercise, result.counting)
                or options != st.session_state.get("vision_options", options)
                or phase8 != st.session_state.get("movement_options", phase8)):
            st.info("Select Analyze video to apply the new settings.")
        _render_result(result)
        if result.phase8:
            render_phase8(result.phase8)
    elif not analyze:
        with st.container(border=True):
            st.subheader("Analyze a workout", anchor=False)
            st.write("Upload a clip, select the exercise and counter, then choose **Analyze video**.")


if __name__ == "__main__":
    main()

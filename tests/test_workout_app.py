"""Streamlit and local video/report integration smoke tests."""

import csv
import io
import json
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pytest

pytest.importorskip("imageio_ffmpeg")

from fitvision import workout
from fitvision.equipment import Box, Detection
from fitvision.pose import PoseResult
from fitvision.segmentation import foreground_from_scores
from fitvision.workout_phase8 import Phase8Options
from fitvision.workout_v2 import V2Options

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def blank_clip(tmp_path):
    path = tmp_path / "blank.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (320, 240))
    assert writer.isOpened()
    try:
        for _ in range(3):
            writer.write(np.zeros((240, 320, 3), dtype=np.uint8))
    finally:
        writer.release()
    return path.read_bytes()


@pytest.fixture
def local_models(monkeypatch, tmp_path):
    model = tmp_path / "model.task"
    model.touch()
    monkeypatch.setenv("FITVISION_POSE_MODEL", str(model))
    monkeypatch.setenv("FITVISION_RECOGNITION_MODEL", str(tmp_path / "missing.pt"))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    return model


@pytest.fixture
def missing_pose(monkeypatch):
    class EmptyPoseEstimator:
        def __init__(self, config):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def estimate(self, frame):
            return PoseResult((), 1_000_000)

    monkeypatch.setattr(workout, "MediaPipePoseEstimator", EmptyPoseEstimator)


def test_video_encoding_and_reports_with_missing_pose(blank_clip, local_models, missing_pose, tmp_path):
    result = workout.analyze_video(blank_clip, "avi", "squat", "fixed", local_models)
    assert result.metrics.frames == 3 and result.metrics.frames_with_pose == 0
    report = json.loads(result.report_json)
    assert report["repetitions"] == [] and report["session"]["measurement_coverage"] == 0
    assert report["processing"]["mean_inference_ms"] == 1
    features = list(csv.DictReader(io.StringIO(result.features_csv.decode())))
    assert [int(row["timestamp_ms"]) for row in features] == [0, 100, 200]
    assert all(row["left_hip_smoothed_deg"] == "" for row in features)
    assert not list(tmp_path.glob("fitvision-*"))
    encoded = tmp_path / "annotated.mp4"
    encoded.write_bytes(result.video)
    with workout.OpenCVSource(encoded) as source:
        assert len(list(source.frames())) == 3


def test_workout_cleans_up_when_processing_fails(blank_clip, local_models, missing_pose, tmp_path, monkeypatch):
    monkeypatch.setattr(workout, "MAX_FRAMES", 2)
    with pytest.raises(workout.WorkoutError, match="Choose a clip under"):
        workout.analyze_video(blank_clip, "avi", "squat", "fixed", local_models)
    assert not list(tmp_path.glob("fitvision-*"))


def test_phase8_is_opt_in_and_preserves_existing_exports(blank_clip, local_models, missing_pose):
    baseline = workout.analyze_video(blank_clip, "avi", "squat", "fixed", local_models)
    coached = workout.analyze_video(blank_clip, "avi", "squat", "fixed", local_models,
                                   phase8=Phase8Options(coach=True))
    assert "movement_analysis" not in json.loads(baseline.report_json)
    assert coached.features_csv == baseline.features_csv
    assert coached.repetitions_csv == baseline.repetitions_csv
    assert coached.summary_csv == baseline.summary_csv
    assert coached.phase8["feedback"] == [] and coached.phase8["phases"][0]["label"] == "unknown"


def test_workout_rejects_undecodable_container(local_models, tmp_path):
    with pytest.raises(workout.WorkoutError, match="could not be opened"):
        workout.analyze_video(b"\x00\x00\x00\x18ftypisom", "mp4", "squat", "fixed", local_models)
    assert not list(tmp_path.glob("fitvision-*"))


def test_optional_stages_export_and_keep_fixed_events(blank_clip, local_models, missing_pose, tmp_path, monkeypatch):
    class Equipment:
        def __init__(self, *_args, **_kwargs):
            pass

        def detect(self, _bgr):
            return (Detection(Box(20, 30, 70, 60), 1, .9),)

    class PersonMask:
        def __init__(self, _model):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            pass

        def segment(self, frame):
            return foreground_from_scores(np.ones((2, 2)), frame.bgr.shape[1], frame.bgr.shape[0])

    monkeypatch.setattr("fitvision.workout_v2.YoloXDetector", Equipment)
    monkeypatch.setattr("fitvision.workout_v2.PersonSegmenter", PersonMask)
    baseline = workout.analyze_video(blank_clip, "avi", "squat", "fixed", local_models)
    options = V2Options(equipment_model=tmp_path / "equipment.onnx",
                        segmentation_model=tmp_path / "person.tflite")
    extended = workout.analyze_video(blank_clip, "avi", "squat", "fixed", local_models, options=options)
    assert extended.repetitions_csv == baseline.repetitions_csv
    assert extended.features_csv == baseline.features_csv
    report = json.loads(extended.report_json)["vision_extensions"]
    assert [row["track_id"] for row in report["tracks"]] == [1, 1]
    assert all(row["foreground_coverage"] == 1.0 for row in report["foreground"])
    assert report["timing"]["detector"]["calls"] == 3
    assert report["timing"]["encoder_write"]["calls"] == 3
    assert extended.v2.tracks_csv.startswith(b"timestamp_ms,track_id")
    assert not list(tmp_path.glob("fitvision-*"))


def test_streamlit_defaults_invalid_upload_and_missing_checkpoint(local_models, tmp_path):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(ROOT / "streamlit_app.py", default_timeout=25).run()
    assert not app.exception
    assert app.selectbox(key="exercise").value == "squat"
    assert app.selectbox(key="counting").value == "fixed"
    assert app.button[0].disabled
    app.file_uploader[0].set_value(("invalid.avi", b"not a video", "video/x-msvideo")).run()
    app.button[0].click().run()
    assert not app.exception and "video format" in app.error[0].value
    assert not app.get("video") and not list(tmp_path.glob("fitvision-*"))
    app.selectbox(key="exercise").set_value("auto").run()
    assert app.button[0].disabled
    assert "local Phase 4 checkpoint" in app.warning[0].value


@pytest.mark.parametrize(("exercise", "joint"), [("squat", "hip"), ("shoulder-press", "elbow")])
def test_streamlit_upload_analyze_download_and_clear(blank_clip, local_models, missing_pose, exercise, joint):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(ROOT / "streamlit_app.py", default_timeout=25).run()
    app.selectbox(key="exercise").set_value(exercise)
    app.file_uploader[0].set_value(("blank.avi", blank_clip, "video/x-msvideo")).run()
    app.button[0].click().run()
    assert not app.exception and not app.error
    assert "No poses were detected" in app.warning[0].value
    assert app.metric[0].value == "0" and len(app.get("video")) == 1
    assert next(box.value for box in app.selectbox if box.label == "Joint") == joint
    assert {button.label for button in app.get("download_button")} == {
        "Session CSV", "Repetitions CSV", "Joint features CSV", "Report JSON"
    }
    app.button[1].click().run()
    assert not app.exception and not app.get("video") and app.button[0].disabled


def test_streamlit_opt_in_keeps_unavailable_equipment_disabled(blank_clip, local_models, missing_pose,
                                                            tmp_path, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("FITVISION_EQUIPMENT_MODEL", str(tmp_path / "missing.onnx"))
    app = AppTest.from_file(ROOT / "streamlit_app.py", default_timeout=25).run()
    equipment = next(widget for widget in app.checkbox if widget.label == "Equipment-assisted analysis")
    assert equipment.disabled
    details = next(widget for widget in app.checkbox if widget.label == "Movement tempo and consistency")
    details.check().run()
    app.file_uploader[0].set_value(("blank.avi", blank_clip, "video/x-msvideo")).run()
    app.button[0].click().run()
    assert not app.exception and not app.error
    assert any(item.value == "Movement and vision details" for item in app.subheader)

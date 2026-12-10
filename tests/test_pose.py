from types import SimpleNamespace

import numpy as np
import pytest

from fitvision import pose
from fitvision.pose import Landmark, MediaPipePoseEstimator, PoseConfig
from fitvision.video import VideoFrame


@pytest.mark.parametrize("confidence", [-0.1, 1.1, float("nan")])
def test_pose_config_rejects_invalid_thresholds(tmp_path, confidence):
    with pytest.raises(ValueError, match="between 0 and 1"):
        PoseConfig(tmp_path / "unused.task", tracking_confidence=confidence)


def test_missing_model_has_actionable_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="See README.md"):
        with MediaPipePoseEstimator(PoseConfig(tmp_path / "missing.task")):
            pytest.fail("Missing model was accepted")


def test_adapter_preserves_indices_visibility_and_timestamp(monkeypatch, tmp_path):
    points = [
        SimpleNamespace(x=0.3, y=0.4, z=-0.1, visibility=0.2, presence=0.8),
        SimpleNamespace(x=float("nan"), y=0.4, z=0.1, visibility=0.9),
        SimpleNamespace(x=0.4, y=0.8, z=0.1, visibility=float("nan")),
    ]
    results = iter([[points], []])

    def detect_for_video(image, timestamp_ms):
        assert image.image_format == "SRGB"
        assert image.data[0, 0].tolist() == [3, 2, 1]
        assert timestamp_ms in (32, 60)
        return SimpleNamespace(pose_landmarks=next(results))

    estimator = MediaPipePoseEstimator(PoseConfig(tmp_path / "unused.task"))
    estimator._task = SimpleNamespace(detect_for_video=detect_for_video)
    estimator._mp = SimpleNamespace(Image=SimpleNamespace,
                                    ImageFormat=SimpleNamespace(SRGB="SRGB"))
    times = iter([2_000, 17_000, 25_000, 35_000])
    monkeypatch.setattr(pose, "perf_counter_ns", lambda: next(times))
    image = np.array([[[1, 2, 3]]], dtype=np.uint8)
    result = estimator.estimate(VideoFrame(0, 32, image))
    assert result.landmarks == (Landmark(0, 0.3, 0.4, -0.1, 0.2, 0.8),
                                Landmark(2, 0.4, 0.8, 0.1, None))
    assert result.inference_ns == 15_000
    assert estimator.estimate(VideoFrame(1, 60, image)).landmarks == ()

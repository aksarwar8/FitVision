import numpy as np

from fitvision import pipeline
from fitvision.features import FeatureExtractor
from fitvision.pipeline import RunMetrics, process_stream
from fitvision.pose import Landmark, PoseResult
from fitvision.video import VideoFrame


class FakeEstimator:
    def estimate(self, frame):
        landmarks = (Landmark(11, 0.5, 0.5, 0, 0.9),) if frame.index == 0 else ()
        return PoseResult(landmarks, (frame.index + 1) * 2_000_000)


def test_stream_measures_inference_and_processing_independently(monkeypatch):
    clock = iter([0, 100_000_000])
    monkeypatch.setattr(pipeline, "perf_counter_ns", lambda: next(clock))
    image = np.zeros((20, 20, 3), dtype=np.uint8)
    read_indices = []
    observed = []

    def frames():
        for index in range(5):
            read_indices.append(index)
            yield VideoFrame(index, index * 40, image)

    def consume(frame, pose, annotated):
        observed.append((frame.index, frame.timestamp_ms, bool(annotated.any())))
        return True

    metrics = RunMetrics()
    process_stream(frames(), FakeEstimator(), consume, metrics, max_frames=2)
    assert read_indices == [0, 1]
    assert observed == [(0, 0, True), (1, 40, False)]
    assert metrics.frames == 2
    assert metrics.frames_with_pose == 1
    assert metrics.mean_inference_ms == 3
    assert metrics.inference_max_ns == 4_000_000
    assert metrics.processing_fps == 20


def test_consumer_can_stop_without_reading_another_frame():
    def frames():
        yield VideoFrame(0, 0, np.zeros((20, 20, 3), dtype=np.uint8))
        raise AssertionError("The stream should stop when the consumer returns False")

    metrics = RunMetrics()
    process_stream(frames(), FakeEstimator(), lambda *_: False, metrics)
    assert metrics.frames == 1


def test_feature_stage_preserves_frame_identity_and_has_separate_timing(monkeypatch):
    clock = iter([0, 10_000, 210_000, 1_000_000])
    monkeypatch.setattr(pipeline, "perf_counter_ns", lambda: next(clock))
    image = np.zeros((20, 40, 3), dtype=np.uint8)
    metrics = RunMetrics()
    observed = []
    process_stream(
        [VideoFrame(0, 30, image)], FakeEstimator(), lambda *_: True, metrics,
        feature_extractor=FeatureExtractor(),
        consume_features=lambda row, _image: observed.append(row),
    )
    assert [(row.frame_index, row.timestamp_ms) for row in observed] == [(0, 30)]
    assert metrics.mean_feature_ms == 0.2
    assert metrics.mean_inference_ms == 2
    assert metrics.processing_fps == 1000

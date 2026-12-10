import csv
import json

import numpy as np
import pytest

from fitvision.features import FeatureExtractor
from fitvision.pose import Landmark, PoseResult
from fitvision.recognition import dataset
from fitvision.recognition.dataset import describe_manifest, read_manifest
from fitvision.recognition.sequence import (
    FEATURE_COUNT, CausalWindows, FeatureScale, WindowSpec, aggregate, frame_vector,
)
from fitvision.video import VideoFrame


def manifest(tmp_path, rows):
    path = tmp_path / "manifest.csv"
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("video", "source_id", "subject_id", "split", "label", "view",
                         "license", "start_ms", "end_ms"))
        writer.writerows(rows)
    return path


@pytest.mark.parametrize(("subject", "source", "error"), [
    ("s1", "v2", "subject"),
    ("", "v1", "source"),
    ("s2", "v2", "content"),
])
def test_manifest_rejects_leakage_before_windowing(tmp_path, subject, source, error):
    for name in ("a.avi", "b.avi"):
        (tmp_path / name).write_bytes(b"identical")
    path = manifest(tmp_path, [
        ("a.avi", "v1", "s1", "train", "squat", "side", "CC BY 4.0", 0, 3000),
        ("b.avi", source, subject, "test", "squat", "side", "CC BY 4.0", 0, 3000),
    ])
    with pytest.raises(ValueError, match=f"Split leakage for {error}"):
        read_manifest(path)


def test_manifest_accepts_adjacent_segments_and_validates_overlaps(tmp_path):
    rows = [
        ("a.avi", "v1", "s1", "train", "squat", "side", "CC BY 4.0", 0, 3000),
        ("a.avi", "v1", "s1", "train", "idle-other", "side", "CC BY 4.0", 3000, None),
    ]
    parsed = read_manifest(manifest(tmp_path, rows), check_content=False)
    audit = describe_manifest(parsed)["train"]
    assert audit["original_videos"] == audit["subjects"] == 1
    assert audit["segments_per_class"] == {"squat": 1, "idle-other": 1}
    rows[1] = (*rows[1][:7], 2999, None)
    with pytest.raises(ValueError, match="Overlapping"):
        read_manifest(manifest(tmp_path, rows), check_content=False)


def test_manifest_rejects_exact_copies_within_a_split(tmp_path):
    for name in ("a.avi", "b.avi"):
        (tmp_path / name).write_bytes(b"identical")
    path = manifest(tmp_path, [
        ("a.avi", "v1", "s1", "train", "squat", "side", "CC BY 4.0", 0, 3000),
        ("b.avi", "v1", "s1", "train", "squat", "side", "CC BY 4.0", 0, 3000),
    ])
    with pytest.raises(ValueError, match="Exact video copy"):
        read_manifest(path)


def test_prepare_keeps_window_timestamps_within_their_manifest_segment(tmp_path, monkeypatch):
    class Input:
        def __init__(self, config):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def frames(self):
            image = np.zeros((24, 32, 3), dtype=np.uint8)
            for i in range(6):
                yield VideoFrame(i, 100 * i, image)

        def estimate(self, frame):
            return PoseResult((), 0)

    monkeypatch.setattr(dataset, "OpenCVSource", Input)
    monkeypatch.setattr(dataset, "MediaPipePoseEstimator", Input)
    (tmp_path / "a.avi").touch()
    path = manifest(tmp_path, [
        ("a.avi", "v1", "s1", "train", "squat", "side", "CC BY 4.0", 300, 600),
        ("a.avi", "v1", "s1", "train", "idle-other", "side", "CC BY 4.0", 0, 300),
    ])
    output = tmp_path / "windows.npz"
    report = dataset.prepare(read_manifest(path), tmp_path / "unused.task", output, WindowSpec(3, 100, 1))
    assert report["pose_frames"] == 6
    with np.load(output, allow_pickle=False) as arrays:
        np.testing.assert_array_equal(arrays["segment"], [1, 0])
        np.testing.assert_array_equal(arrays["start_ms"], [0, 300])
        np.testing.assert_array_equal(arrays["end_ms"], [200, 500])
        assert not arrays["observed"].any()
        segments = json.loads(arrays["segments"].item())
        assert segments[0]["manifest_record"] == 1 and segments[0]["label"] == "squat"
        assert segments[1]["manifest_record"] == 2 and segments[1]["label"] == "idle-other"


def test_causal_window_does_not_use_future_row_and_masks_stale_samples():
    spec = WindowSpec(3, 100, 1, 125)
    timeline = CausalWindows(spec)
    past = np.ones(FEATURE_COUNT, dtype=np.float32)
    future = past * 2
    assert timeline.push(0, past) == []
    row, = timeline.push(250, future)
    assert (row.start_ms, row.end_ms) == (0, 200)
    np.testing.assert_array_equal(row.values[:2], np.stack([past, past]))
    assert np.isnan(row.values[-1]).all()
    row, = timeline.push(300, np.full_like(past, np.nan))
    assert np.isnan(row.values[-1]).all()
    assert timeline.push(1000, future) == []
    with pytest.raises(ValueError, match="strictly increasing"):
        timeline.push(1000, past)


def test_body_features_require_a_reference_and_mask_missing_axes():
    landmarks = tuple(Landmark(i, x, y, 0, 1) for i, x, y in
                      [(11, 0.4, 0.25), (12, 0.6, 0.25), (23, 0.4, 0.5), (24, 0.6, 0.5)])
    features = FeatureExtractor()
    row = features.extract(0, 0, landmarks, 200, 100)
    vector = frame_vector(row, landmarks, 200, 100)
    np.testing.assert_allclose(vector[20:24], [-0.8, -1, 0.8, -1])
    assert np.isnan(vector[24:26]).all()
    cropped = landmarks[:-1]
    row = features.extract(1, 100, cropped, 200, 100)
    assert np.isnan(frame_vector(row, cropped, 200, 100)[20:]).all()


def test_scale_and_aggregates_distinguish_missing_values_from_observed_zero():
    values = np.full((2, 3, FEATURE_COUNT), np.nan, dtype=np.float32)
    values[:, :, 0] = 0
    values[1, :, 1] = 3
    scale = FeatureScale.fit(values)
    data = scale.encode(values)
    assert np.isfinite(data).all()
    assert data[0, 0, 0] == data[0, 0, 1] == 0
    assert data[0, 0, FEATURE_COUNT] == 1 and data[0, 0, FEATURE_COUNT + 1] == 0
    assert aggregate(data).shape == (2, FEATURE_COUNT * 5)
    assert np.isfinite(aggregate(data)).all()

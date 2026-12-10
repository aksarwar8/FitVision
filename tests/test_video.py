from itertools import islice

import cv2
import numpy as np
import pytest

from fitvision import video
from fitvision.video import FileTimestamps, OpenCVSource, VideoInputError


class FakeCapture:
    def __init__(self, frames=(), *, opens=True, frame_count=0):
        self.frames = iter(frames)
        self.opens = opens
        self.frame_count = frame_count
        self.input = None
        self.released = False

    def open(self, source):
        self.input = source
        return self.opens

    def read(self):
        return next(self.frames, (False, None))

    def get(self, prop):
        if prop == cv2.CAP_PROP_FPS:
            return 25.0
        if prop == cv2.CAP_PROP_FRAME_COUNT:
            return self.frame_count
        return 0.0

    def release(self):
        self.released = True


def test_file_timestamps_prefer_valid_positions_and_fall_back():
    timestamps = FileTimestamps(25.0)
    positions = [0, 43.2, 43.2, float("nan"), 171.3, 150]
    assert [timestamps.resolve(i, pos) for i, pos in enumerate(positions)] == [
        0, 43, 80, 120, 171, 200
    ]


def test_file_timestamps_remain_strict_with_unavailable_metadata():
    timestamps = FileTimestamps(float("nan"))
    assert [timestamps.resolve(i, -1) for i in range(4)] == [0, 33, 67, 100]
    timestamps = FileTimestamps(2000)
    assert [timestamps.resolve(i, 0) for i in range(4)] == [0, 1, 2, 3]


def test_missing_file_is_rejected_before_open(monkeypatch, tmp_path):
    def unexpected_capture():
        pytest.fail("Missing paths should be rejected before allocating a capture")

    monkeypatch.setattr(video.cv2, "VideoCapture", unexpected_capture)
    with pytest.raises(VideoInputError, match="does not exist"):
        with OpenCVSource(tmp_path / "missing.mp4"):
            pytest.fail("Missing source was opened")


def test_camera_open_failure_releases_capture(monkeypatch):
    capture = FakeCapture(opens=False)
    monkeypatch.setattr(video.cv2, "VideoCapture", lambda: capture)
    with pytest.raises(VideoInputError, match="Could not open camera"):
        with OpenCVSource(2):
            pytest.fail("Unavailable camera was opened")
    assert capture.input == 2
    assert capture.released


@pytest.mark.parametrize("camera", [-1, 2**31])
def test_invalid_camera_index(camera):
    with pytest.raises(VideoInputError, match="Camera index"):
        OpenCVSource(camera)


def test_video_source_returns_frames_and_releases_at_eof(monkeypatch, tmp_path):
    path = tmp_path / "input.mp4"
    path.touch()
    image = np.zeros((8, 10, 3), dtype=np.uint8)
    capture = FakeCapture([(True, image), (True, image)], frame_count=2)
    monkeypatch.setattr(video.cv2, "VideoCapture", lambda: capture)
    with OpenCVSource(path) as source:
        frames = list(source.frames())
    assert [(frame.index, frame.timestamp_ms) for frame in frames] == [(0, 0), (1, 40)]
    assert frames[0].bgr is image
    assert capture.input == str(path)
    assert capture.released


def test_file_with_no_decodable_frames_is_an_error(monkeypatch, tmp_path):
    path = tmp_path / "unreadable.mp4"
    path.touch()
    capture = FakeCapture([(True, np.empty((0, 0, 3), dtype=np.uint8))])
    monkeypatch.setattr(video.cv2, "VideoCapture", lambda: capture)
    with pytest.raises(VideoInputError, match="no decodable frames"):
        with OpenCVSource(path) as source:
            list(source.frames())
    assert capture.released


def test_early_decode_stop_logs_warning(monkeypatch, tmp_path, caplog):
    path = tmp_path / "partial.mp4"
    path.touch()
    image = np.zeros((8, 10, 3), dtype=np.uint8)
    capture = FakeCapture([(True, image)], frame_count=4)
    monkeypatch.setattr(video.cv2, "VideoCapture", lambda: capture)
    with OpenCVSource(path) as source:
        assert len(list(source.frames())) == 1
    assert "Decoding ended after 1 frames" in caplog.text


def test_camera_retries_and_uses_monotonic_time(monkeypatch, caplog):
    image = np.zeros((8, 10, 3), dtype=np.uint8)
    capture = FakeCapture([(True, image), (False, None), (True, image), (True, image)])
    times = iter([120_000_000, 200_000_000, 200_000_000])
    delays = []
    monkeypatch.setattr(video.cv2, "VideoCapture", lambda: capture)
    monkeypatch.setattr(video, "monotonic_ns", lambda: next(times))
    monkeypatch.setattr(video, "sleep", delays.append)
    with OpenCVSource(0) as source:
        frames = list(islice(source.frames(), 3))
    assert [(frame.index, frame.timestamp_ms) for frame in frames] == [(0, 0), (1, 80), (2, 81)]
    assert delays == [video.CAMERA_RETRY_SECONDS]
    assert "Camera recovered after 1 failed reads" in caplog.text


def test_camera_stops_after_bounded_consecutive_failures(monkeypatch):
    capture = FakeCapture()
    delays = []
    monkeypatch.setattr(video.cv2, "VideoCapture", lambda: capture)
    monkeypatch.setattr(video, "sleep", delays.append)
    with pytest.raises(VideoInputError, match="failed to return a frame 5 times"):
        with OpenCVSource(0) as source:
            next(source.frames())
    assert len(delays) == video.CAMERA_FAILURE_LIMIT - 1
    assert capture.released

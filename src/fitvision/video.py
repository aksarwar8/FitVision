"""OpenCV capture and stream-relative frame timestamps."""

import logging
from collections.abc import Iterator
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from time import monotonic_ns, sleep
from types import TracebackType

import cv2
import numpy as np
from numpy.typing import NDArray

LOGGER = logging.getLogger(__name__)
FALLBACK_FPS = 30.0
CAMERA_FAILURE_LIMIT = 5
CAMERA_RETRY_SECONDS = 0.05


class VideoInputError(RuntimeError):
    """A source could not be opened or could no longer supply frames."""


@dataclass(frozen=True, slots=True)
class VideoFrame:
    index: int
    timestamp_ms: int
    bgr: NDArray[np.uint8]


@dataclass(frozen=True, slots=True)
class FileVideoInfo:
    fps: float
    frame_count: int | None


class FileTimestamps:
    """Use decoder positions with a frame-rate fallback and strict ordering."""

    def __init__(self, fps: float) -> None:
        self._fps = fps if isfinite(fps) and fps > 0 else FALLBACK_FPS
        self._previous_ms = -1

    def resolve(self, index: int, position_ms: float) -> int:
        if isfinite(position_ms) and position_ms >= 0:
            timestamp_ms = round(position_ms)
        else:
            timestamp_ms = -1
        if timestamp_ms <= self._previous_ms:
            timestamp_ms = round(index * 1000 / self._fps)
        self._previous_ms = max(timestamp_ms, self._previous_ms + 1)
        return self._previous_ms


class OpenCVSource:
    """Own a capture for one file or camera session."""

    def __init__(self, source: Path | int) -> None:
        if isinstance(source, int) and not 0 <= source <= 2**31 - 1:
            raise VideoInputError("Camera index must be between 0 and 2147483647.")
        self._source = source
        self._is_camera = isinstance(source, int)
        self._capture: cv2.VideoCapture | None = None

    def __enter__(self) -> "OpenCVSource":
        if self._capture is not None:
            raise RuntimeError("Video source is already open.")
        if isinstance(self._source, Path) and not self._source.is_file():
            raise VideoInputError(f"Video file does not exist or is not a file: {self._source}")

        capture = cv2.VideoCapture()
        try:
            if not capture.open(self._source if self._is_camera else str(self._source)):
                label = "camera" if self._is_camera else "video file"
                raise VideoInputError(f"Could not open {label}: {self._source}")
        except BaseException:
            capture.release()
            raise
        self._capture = capture
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if self._capture is not None:
            self._capture.release()
            self._capture = None

    def frames(self) -> Iterator[VideoFrame]:
        capture = self._capture
        if capture is None:
            raise RuntimeError("Open the video source before reading frames.")

        if not self._is_camera:
            yield from self._file_frames(capture)
            return

        frame_index = consecutive_failures = 0
        first_frame_ns: int | None = None
        previous_ms = -1
        while True:
            ok, image = capture.read()
            if not ok or image is None or not image.size:
                consecutive_failures += 1
                if consecutive_failures == CAMERA_FAILURE_LIMIT:
                    raise VideoInputError(
                        f"Camera {self._source} failed to return a frame "
                        f"{CAMERA_FAILURE_LIMIT} times in a row."
                    )
                sleep(CAMERA_RETRY_SECONDS)
                continue

            if consecutive_failures:
                LOGGER.warning("Camera recovered after %d failed reads.", consecutive_failures)
                consecutive_failures = 0
            captured_ns = monotonic_ns()
            if first_frame_ns is None:
                first_frame_ns = captured_ns
            previous_ms = max((captured_ns - first_frame_ns) // 1_000_000, previous_ms + 1)
            yield VideoFrame(frame_index, previous_ms, image)
            frame_index += 1

    def file_info(self) -> FileVideoInfo:
        if self._capture is None or self._is_camera:
            raise RuntimeError("Open a video file before reading its metadata.")
        fps = self._capture.get(cv2.CAP_PROP_FPS)
        count = self._capture.get(cv2.CAP_PROP_FRAME_COUNT)
        return FileVideoInfo(fps if isfinite(fps) and fps > 0 else FALLBACK_FPS,
                             round(count) if isfinite(count) and count >= 1 else None)

    def frame_dimensions(self) -> tuple[int, int] | None:
        if self._capture is None or self._is_camera:
            raise RuntimeError("Open a video file before reading its metadata.")
        size = tuple(self._capture.get(key) for key in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
        return tuple(round(v) for v in size) if all(isfinite(v) and v >= 1 for v in size) else None

    def _file_frames(self, capture: cv2.VideoCapture) -> Iterator[VideoFrame]:
        timestamps = FileTimestamps(capture.get(cv2.CAP_PROP_FPS))
        frame_count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        frame_index = 0
        while True:
            ok, image = capture.read()
            if not ok or image is None or not image.size:
                if frame_index == 0:
                    raise VideoInputError(f"Video has no decodable frames: {self._source}")
                if isfinite(frame_count) and frame_index < frame_count:
                    LOGGER.warning(
                        "Decoding ended after %d frames; metadata reports %.0f frames.",
                        frame_index,
                        frame_count,
                    )
                return
            timestamp_ms = timestamps.resolve(frame_index, capture.get(cv2.CAP_PROP_POS_MSEC))
            yield VideoFrame(frame_index, timestamp_ms, image)
            frame_index += 1

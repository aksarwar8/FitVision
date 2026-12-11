"""Backend-independent pose data and the MediaPipe Tasks adapter."""

from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from time import perf_counter_ns
from types import TracebackType
from typing import Protocol

import cv2

from .video import VideoFrame


@dataclass(frozen=True, slots=True)
class Landmark:
    index: int
    x: float
    y: float
    z: float
    visibility: float | None
    presence: float | None = None


@dataclass(frozen=True, slots=True)
class PoseResult:
    landmarks: tuple[Landmark, ...]
    inference_ns: int
    world_landmarks: tuple[Landmark, ...] = ()


class PoseEstimator(Protocol):
    def estimate(self, frame: VideoFrame) -> PoseResult: ...


@dataclass(frozen=True, slots=True)
class PoseConfig:
    model_path: Path
    detection_confidence: float = 0.5
    presence_confidence: float = 0.5
    tracking_confidence: float = 0.5

    def __post_init__(self) -> None:
        thresholds = (
            self.detection_confidence,
            self.presence_confidence,
            self.tracking_confidence,
        )
        for threshold in thresholds:
            if not 0 <= threshold <= 1:
                raise ValueError("Pose confidence thresholds must be between 0 and 1.")


class MediaPipePoseEstimator:
    """Track one pose with synchronous VIDEO mode and the CPU delegate."""

    def __init__(self, config: PoseConfig, *, include_world: bool = False) -> None:
        self._config = config
        self._include_world = include_world
        self._task = None

    def __enter__(self) -> "MediaPipePoseEstimator":
        if self._task is not None:
            raise RuntimeError("Pose estimator is already open.")
        if not self._config.model_path.is_file():
            raise FileNotFoundError(
                f"Pose model not found: {self._config.model_path}. See README.md for setup."
            )

        import mediapipe as mp

        self._mp = mp
        base_options = mp.tasks.BaseOptions(
            model_asset_path=str(self._config.model_path),
            delegate=mp.tasks.BaseOptions.Delegate.CPU,
        )
        options = mp.tasks.vision.PoseLandmarkerOptions(
            base_options=base_options,
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=self._config.detection_confidence,
            min_pose_presence_confidence=self._config.presence_confidence,
            min_tracking_confidence=self._config.tracking_confidence,
            output_segmentation_masks=False,
        )
        self._task = mp.tasks.vision.PoseLandmarker.create_from_options(options)
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if self._task is not None:
            task, self._task = self._task, None
            task.close()

    def estimate(self, frame: VideoFrame) -> PoseResult:
        if self._task is None:
            raise RuntimeError("Open the pose estimator before processing frames.")
        rgb = cv2.cvtColor(frame.bgr, cv2.COLOR_BGR2RGB)
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        start_ns = perf_counter_ns()
        result = self._task.detect_for_video(image, frame.timestamp_ms)
        inference_ns = perf_counter_ns() - start_ns

        image = media_landmarks(result.pose_landmarks[0]) if result.pose_landmarks else ()
        world = (media_landmarks(result.pose_world_landmarks[0])
                 if self._include_world and result.pose_world_landmarks else ())
        return PoseResult(image, inference_ns, world)


def media_landmarks(points) -> tuple[Landmark, ...]:
    landmarks = []
    for index, point in enumerate(points):
        if not all(isfinite(value) for value in (point.x, point.y, point.z)):
            continue
        visibility = point.visibility
        if visibility is not None and not isfinite(visibility):
            visibility = None
        landmarks.append(Landmark(index, point.x, point.y, point.z, visibility,
                                  getattr(point, "presence", None)))
    return tuple(landmarks)

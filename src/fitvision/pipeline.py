"""Process frames without buffering the video or accumulating timing samples."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from itertools import islice
from time import perf_counter_ns
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from .features import FeatureExtractor, FrameFeatures
from .pose import PoseEstimator, PoseResult
from .render import draw_pose
from .repetitions import Counter, RepEvent
from .video import VideoFrame

FrameConsumer = Callable[[VideoFrame, PoseResult, NDArray[np.uint8]], bool]
FeatureConsumer = Callable[[FrameFeatures, NDArray[np.uint8]], None]


class RecognitionStage(Protocol):
    def update(self, frame: VideoFrame, pose: PoseResult, features: FrameFeatures) -> RepEvent | None: ...


@dataclass(slots=True)
class RunMetrics:
    frames: int = 0
    frames_with_pose: int = 0
    inference_total_ns: int = 0
    inference_max_ns: int = 0
    elapsed_ns: int = 0
    feature_frames: int = 0
    feature_total_ns: int = 0
    feature_max_ns: int = 0
    counter_frames: int = 0
    counter_total_ns: int = 0
    counter_max_ns: int = 0

    def record(self, pose: PoseResult) -> None:
        self.frames += 1
        self.frames_with_pose += bool(pose.landmarks)
        self.inference_total_ns += pose.inference_ns
        self.inference_max_ns = max(self.inference_max_ns, pose.inference_ns)

    @property
    def mean_inference_ms(self) -> float | None:
        return self.inference_total_ns / self.frames / 1_000_000 if self.frames else None

    def record_features(self, elapsed_ns: int) -> None:
        self.feature_frames += 1
        self.feature_total_ns += elapsed_ns
        self.feature_max_ns = max(self.feature_max_ns, elapsed_ns)

    @property
    def mean_feature_ms(self) -> float | None:
        if self.feature_frames:
            return self.feature_total_ns / self.feature_frames / 1_000_000
        return None

    def record_counter(self, elapsed_ns: int) -> None:
        self.counter_frames += 1
        self.counter_total_ns += elapsed_ns
        self.counter_max_ns = max(self.counter_max_ns, elapsed_ns)

    @property
    def mean_counter_ms(self) -> float | None:
        if self.counter_frames:
            return self.counter_total_ns / self.counter_frames / 1_000_000
        return None

    @property
    def processing_fps(self) -> float:
        return self.frames * 1_000_000_000 / self.elapsed_ns if self.elapsed_ns else 0.0


def process_stream(
    frames: Iterable[VideoFrame],
    estimator: PoseEstimator,
    consume: FrameConsumer,
    metrics: RunMetrics,
    *,
    min_visibility: float = 0.5,
    max_frames: int | None = None,
    feature_extractor: FeatureExtractor | None = None,
    consume_features: FeatureConsumer | None = None,
    rep_counter: Counter | None = None,
    recognition: RecognitionStage | None = None,
    consume_rep: Callable[[RepEvent], None] | None = None,
    prepare_preview: Callable[[VideoFrame], NDArray[np.uint8]] | None = None,
) -> None:
    """Run inference and rendering in stream order until the consumer asks to stop."""
    if (rep_counter is not None or recognition is not None) and feature_extractor is None:
        raise ValueError("Repetition counting and recognition require a feature extractor.")
    if rep_counter is not None and recognition is not None:
        raise ValueError("Choose either manual counting or automatic recognition.")
    start_ns = perf_counter_ns()
    try:
        for frame in islice(frames, max_frames):
            pose = estimator.estimate(frame)
            background = frame.bgr if prepare_preview is None else prepare_preview(frame)
            annotated = draw_pose(background, pose.landmarks, min_visibility)
            if feature_extractor is not None:
                height, width = frame.bgr.shape[:2]
                feature_start_ns = perf_counter_ns()
                features = feature_extractor.extract(
                    frame.index, frame.timestamp_ms, pose.landmarks, width, height
                )
                metrics.record_features(perf_counter_ns() - feature_start_ns)
                if rep_counter is not None or recognition is not None:
                    counter_start_ns = perf_counter_ns()
                    event = (recognition.update(frame, pose, features) if recognition is not None
                             else rep_counter.update(features, pose.landmarks))
                    metrics.record_counter(perf_counter_ns() - counter_start_ns)
                    if event is not None and consume_rep is not None:
                        consume_rep(event)
                if consume_features is not None:
                    consume_features(features, annotated)
            keep_going = consume(frame, pose, annotated)
            metrics.record(pose)
            if not keep_going:
                break
    finally:
        metrics.elapsed_ns = perf_counter_ns() - start_ns

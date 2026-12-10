"""Causal recognition and repetition routing independent of model implementation."""

import logging
from collections.abc import Callable
from dataclasses import dataclass, replace
from math import expm1, isfinite
from typing import Protocol

import numpy as np

from ..features import FrameFeatures
from ..pose import PoseResult
from ..repetitions import Counter, Phase, RepEvent, SessionSummary
from ..video import VideoFrame
from .sequence import CLASSES, CausalWindows, Vector, WindowSpec, frame_vector

UNKNOWN = "unknown"
LOGGER = logging.getLogger(__name__)


class ProbabilityModel(Protocol):
    spec: WindowSpec
    min_coverage: float

    def probabilities(self, windows: Vector) -> Vector: ...


@dataclass(frozen=True, slots=True)
class Prediction:
    timestamp_ms: int
    label: str
    confidence: float | None
    measurement_coverage: float
    continuous: bool = True
    is_window: bool = True


class CausalRecognizer:
    def __init__(self, model: ProbabilityModel, confidence: float = 0.6, smoothing_ms: float = 350) -> None:
        if not 0 <= confidence <= 1 or not isfinite(smoothing_ms) or smoothing_ms < 0:
            raise ValueError("Invalid recognition confidence or smoothing time.")
        self.model = model
        self.confidence = confidence
        self.smoothing_ms = smoothing_ms
        self._windows = CausalWindows(model.spec)
        self._previous: Vector | None = None
        self._prediction_ms: int | None = None
        self._frame_ms: int | None = None

    def observe(self, timestamp_ms: int, row: Vector) -> Prediction | None:
        windows = self._windows.push(timestamp_ms, row)
        gap = (self._frame_ms is not None
               and timestamp_ms - self._frame_ms > self.model.spec.span_ms + self.model.spec.max_age_ms)
        self._frame_ms = timestamp_ms
        continuous = not gap and len(windows) <= 1
        if not continuous:
            self._previous = None
            self._prediction_ms = None
        if gap:
            return Prediction(timestamp_ms, UNKNOWN, None, 0.0, continuous=False, is_window=False)
        if not windows:
            return None
        window = windows[-1]
        coverage = float(np.isfinite(window.values).mean())
        if coverage < self.model.min_coverage:
            self._previous = None
            self._prediction_ms = None
            return Prediction(window.end_ms, UNKNOWN, None, coverage, continuous=continuous)

        probabilities = self.model.probabilities(window.values[None, ...])[0]
        if not np.isfinite(probabilities).all():
            self._previous = None
            self._prediction_ms = None
            return Prediction(window.end_ms, UNKNOWN, None, coverage, continuous=continuous)
        smoothed = probabilities
        if self._previous is not None and self.smoothing_ms:
            elapsed = window.end_ms - self._prediction_ms
            alpha = -expm1(-elapsed / self.smoothing_ms)
            smoothed = self._previous + alpha * (probabilities - self._previous)
        self._previous, self._prediction_ms = smoothed, window.end_ms
        winner = int(smoothed.argmax())
        confidence = float(smoothed[winner])
        accepted = winner == int(probabilities.argmax()) and min(confidence, probabilities[winner]) >= self.confidence
        return Prediction(window.end_ms, CLASSES[winner] if accepted else UNKNOWN, confidence, coverage,
                          continuous=continuous)


class ExerciseSwitch:
    """Require persistent evidence and preserve the active route during an attempt."""

    def __init__(self, hold_ms: float = 600) -> None:
        if not isfinite(hold_ms) or hold_ms < 0:
            raise ValueError("Exercise switch hold time must be nonnegative.")
        self.hold_ms = hold_ms
        self.label = UNKNOWN
        self._pending = UNKNOWN
        self._since = 0

    def observe(self, prediction: Prediction, *, locked: bool) -> bool:
        label, timestamp = prediction.label, prediction.timestamp_ms
        if not prediction.continuous or label == self.label or label != self._pending:
            self._pending, self._since = label, timestamp
        if label == self.label or locked or (prediction.is_window and timestamp - self._since < self.hold_ms):
            return False
        self.label = label
        return True


@dataclass(frozen=True, slots=True)
class RecognitionSummary(SessionSummary):
    routed_label: str
    prediction_windows: int
    accepted_windows: int
    classification_coverage: float | None


class AutomaticCounter:
    def __init__(
        self, recognizer: CausalRecognizer, factory: Callable[[str], Counter], hold_ms: float,
        on_prediction: Callable[[Prediction, str], None] | None = None,
    ) -> None:
        self.recognizer = recognizer
        self.factory = factory
        self.switch = ExerciseSwitch(hold_ms)
        self.active: Counter | None = None
        self.prediction: Prediction | None = None
        self.on_prediction = on_prediction
        self.repetitions = 0
        self._first_ms: int | None = None
        self._last_ms: int | None = None
        self._frames = self._valid = self._windows = self._accepted = 0
        self._discarded = self._resets = self._duration = 0
        self._amplitude = 0.0

    def update(self, frame: VideoFrame, pose: PoseResult, features: FrameFeatures) -> RepEvent | None:
        self._frames += 1
        if self._first_ms is None:
            self._first_ms = frame.timestamp_ms
        self._last_ms = frame.timestamp_ms
        height, width = frame.bgr.shape[:2]
        prediction = self.recognizer.observe(
            frame.timestamp_ms, frame_vector(features, pose.landmarks, width, height)
        )
        event = None
        if self.active is not None:
            event = self.active.update(features, pose.landmarks)
            self._valid += self.active.primary_angle is not None
            if event is not None:
                self.repetitions += 1
                self._duration += event.duration_ms
                self._amplitude += event.range_of_motion_deg
                event = replace(event, repetition=self.repetitions)
        if prediction is not None:
            self.prediction = prediction
            self._windows += prediction.is_window
            self._accepted += prediction.is_window and prediction.label != UNKNOWN
            current = self.active.summary() if self.active is not None else None
            if self.switch.observe(prediction, locked=current is not None and current.unfinished_attempt):
                if current is not None:
                    self._discarded += current.discarded_attempts
                    self._resets += current.tracking_resets
                route = self.switch.label
                self.active = self.factory(route) if route in CLASSES[:-1] else None
                LOGGER.info("Automatic exercise route %s at %d ms", route, prediction.timestamp_ms)
            if self.on_prediction is not None:
                self.on_prediction(prediction, self.switch.label)
        return event

    def summary(self) -> RecognitionSummary:
        current = self.active.summary() if self.active is not None else None
        reps = self.repetitions
        return RecognitionSummary(
            exercise="auto", strategy="auto",
            first_timestamp_ms=self._first_ms, last_timestamp_ms=self._last_ms,
            observed_frames=self._frames, valid_frames=self._valid,
            measurement_coverage=self._valid / self._frames if self._frames else None,
            repetitions=reps, discarded_attempts=self._discarded + (current.discarded_attempts if current else 0),
            tracking_resets=self._resets + (current.tracking_resets if current else 0),
            final_phase=current.final_phase if current else Phase.UNKNOWN,
            unfinished_attempt=current.unfinished_attempt if current else False,
            mean_rep_duration_ms=self._duration / reps if reps else None,
            mean_range_of_motion_deg=self._amplitude / reps if reps else None,
            routed_label=self.switch.label, prediction_windows=self._windows, accepted_windows=self._accepted,
            classification_coverage=self._accepted / self._windows if self._windows else None,
        )

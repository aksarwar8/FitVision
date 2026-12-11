"""Abstaining timeline from causal exercise predictions and observed rest."""

from dataclasses import dataclass
from math import isfinite

from .exercises import PROFILES
from .recognition.live import Prediction


@dataclass(frozen=True, slots=True)
class Interval:
    start_ms: int
    end_ms: int
    label: str
    confidence: float


class Timeline:
    def __init__(self, max_gap_ms: int = 500):
        self.intervals: list[Interval] = []
        self.current: tuple[int, str, float] | None = None
        self.last = -1
        if max_gap_ms <= 0:
            raise ValueError("Timeline gap must be positive.")
        self.max_gap_ms = max_gap_ms

    def update(self, time: int, label: str, confidence: float = 0.) -> None:
        if time <= self.last or time < 0 or not 0 <= confidence <= 1:
            raise ValueError("Timeline inputs require increasing timestamps and fractional confidence.")
        if self.current is not None:
            start, previous, score = self.current
            if time - self.last > self.max_gap_ms and previous != "unknown":
                cutoff = self.last + self.max_gap_ms
                self.intervals.append(Interval(start, cutoff, previous, score))
                start, previous, score = cutoff, "unknown", 0.
            if previous == label:
                self.current = start, previous, min(score, confidence)
                self.last = time
                return
            self.intervals.append(Interval(start, time, previous, score))
        self.current = time, label, confidence
        self.last = time

    def result(self, end_ms: int) -> list[Interval]:
        if self.current is None:
            return []
        if end_ms < self.last:
            raise ValueError("Timeline end precedes its most recent observation.")
        start, label, score = self.current
        return self.intervals + ([Interval(start, end_ms, label, score)] if end_ms > start else [])


class WorkoutSegmenter:
    """An abstaining online change detector over causal window labels."""

    def __init__(self, *, min_confidence: float = .65, change_ms: int = 420, stale_ms: int = 650):
        if not 0 < min_confidence <= 1 or change_ms < 0 or stale_ms <= 0:
            raise ValueError("Invalid workout timeline settings.")
        self.min_confidence, self.change_ms, self.stale_ms = min_confidence, change_ms, stale_ms
        self.timeline = Timeline()
        self._prediction = None
        self._candidate = None
        self._since = 0

    def update(self, time: int, prediction: Prediction | None, still: bool) -> str:
        if prediction is not None:
            if prediction.timestamp_ms > time:
                raise ValueError("Exercise predictions must be causal.")
            self._prediction = prediction
        current = self._prediction
        label, confidence = "unknown", 0.
        if current is not None and time - current.timestamp_ms <= self.stale_ms and current.continuous:
            score = current.confidence
            if score is not None and isfinite(score) and self.min_confidence <= score <= 1:
                if current.label in PROFILES:
                    label, confidence = current.label, score
                elif current.label == "idle-other" and still:
                    label, confidence = "rest", score
        if label != self._candidate:
            self._candidate, self._since = label, time
        if label != "unknown" and time - self._since < self.change_ms:
            label, confidence = "transition", 0.
        self.timeline.update(time, label, confidence)
        return label


class Stillness:
    """Require several visible, quiet angle traces before accepting an idle window as rest."""

    def __init__(self):
        self._start = self._last = None

    def update(self, features) -> bool:
        time = features.timestamp_ms
        speeds = [abs(joint.velocity_deg_s) for joint in features.joints.values()
                  if joint.velocity_deg_s is not None]
        if (len(speeds) < 4 or max(speeds) >= 12
                or (self._last is not None and time - self._last > 220)):
            self._start = None
        elif self._start is None:
            self._start = time
        self._last = time
        return self._start is not None and time - self._start >= 400

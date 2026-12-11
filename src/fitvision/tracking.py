"""Class-aware equipment tracking with run-local IDs and timestamp-based motion."""

from collections import deque
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from .equipment import Box, Detection

State = Literal["tentative", "confirmed", "lost", "terminated"]
Mode = Literal["greedy", "kalman", "byte"]


@dataclass(frozen=True, slots=True)
class TrackConfig:
    mode: Mode = "byte"
    match_iou: float = .25
    low_match_iou: float = .15
    high_score: float = .45
    low_score: float = .1
    confirm_hits: int = 2
    max_gap_ms: int = 700
    history: int = 90
    detection_interval: int = 1

    def __post_init__(self) -> None:
        if (self.mode not in ("greedy", "kalman", "byte") or
                not 0 < self.low_score <= self.high_score <= 1 or
                not 0 < self.match_iou <= 1 or not 0 < self.low_match_iou <= 1 or
                any(type(value) is not int or value < 1 for value in (
                    self.confirm_hits, self.max_gap_ms, self.history, self.detection_interval
                ))):
            raise ValueError("Invalid equipment tracking configuration.")


@dataclass(frozen=True, slots=True)
class TrackPoint:
    timestamp_ms: int
    box: Box
    observed: bool


@dataclass(frozen=True, slots=True)
class Track:
    id: int
    class_id: int
    confidence: float
    state: State
    point: TrackPoint
    trajectory: tuple[TrackPoint, ...]


def box_center(box: Box) -> tuple[float, float]:
    return (box.x1 + box.x2) / 2, (box.y1 + box.y2) / 2


def assign(weights: np.ndarray, minimum: float, *, greedy: bool = False) -> list[tuple[int, int]]:
    """Match valid edges with explicit unmatched alternatives."""
    if not weights.size:
        return []
    if greedy:
        rows, cols = np.nonzero(weights >= minimum)
        edges = sorted(zip(rows, cols), key=lambda edge: (-weights[edge], *edge))
        matched_rows, matched_cols, matches = set(), set(), []
        for i, j in edges:
            if i not in matched_rows and j not in matched_cols:
                matches.append((i, j))
                matched_rows.add(i)
                matched_cols.add(j)
        return matches
    from scipy.optimize import linear_sum_assignment

    n, m = weights.shape
    scores = np.zeros((n, m + n))
    scores[:, :m] = np.where(weights >= minimum, weights, -1.0)
    rows, cols = linear_sum_assignment(scores, maximize=True)
    return [(int(i), int(j)) for i, j in zip(rows, cols) if j < m and scores[i, j] >= minimum]


class BoxKalman:
    """Constant velocity on box center and size, with elapsed seconds as delta t."""

    def __init__(self, box: Box):
        self.mean = np.r_[self.measurement(box), np.zeros(4)]
        self.covariance = np.diag([64.] * 4 + [1600.] * 4)

    @staticmethod
    def measurement(box: Box) -> np.ndarray:
        return np.array((*box_center(box), *box.xywh[2:]))

    def predict(self, seconds: float) -> None:
        transition = np.eye(8)
        transition[:4, 4:] = np.eye(4) * seconds
        acceleration = np.vstack((np.eye(4) * seconds**2 / 2, np.eye(4) * seconds))
        self.mean = transition @ self.mean
        self.covariance = transition @ self.covariance @ transition.T + 400 * acceleration @ acceleration.T

    def update(self, box: Box) -> None:
        measurement_noise = np.eye(4) * 16
        gain = np.linalg.solve(self.covariance[:4, :4] + measurement_noise,
                               self.covariance[:4, :]).T
        self.mean += gain @ (self.measurement(box) - self.mean[:4])
        residual = np.eye(8)
        residual[:, :4] -= gain
        self.covariance = residual @ self.covariance @ residual.T + gain @ measurement_noise @ gain.T

    def box(self) -> Box:
        x, y, w, h = self.mean[:4]
        w, h = max(1., w), max(1., h)
        x1, y1 = max(0., x - w / 2), max(0., y - h / 2)
        return Box(x1, y1, max(x1 + 1., x + w / 2), max(y1 + 1., y + h / 2))


@dataclass(slots=True)
class _TrackState:
    id: int
    detection: Detection
    state: State
    last_observed_ms: int
    history: deque[TrackPoint]
    motion: BoxKalman | None
    hits: int = 1
    observed: bool = True

    @property
    def box(self) -> Box:
        return self.detection.box if self.motion is None else self.motion.box()

    def snapshot(self, timestamp_ms: int) -> Track:
        point = TrackPoint(timestamp_ms, self.detection.box if self.observed else self.box, self.observed)
        return Track(self.id, self.detection.class_id, self.detection.confidence,
                     self.state, point, tuple(self.history))


class EquipmentTracker:
    """Each instance owns one stream. None denotes an unsampled detection frame."""

    def __init__(self, config: TrackConfig = TrackConfig()) -> None:
        self.config = config
        self._tracks: dict[int, _TrackState] = {}
        self._next_id = 1
        self._last_ms = -1
        self.terminated: tuple[Track, ...] = ()

    def needs_detection(self, index: int) -> bool:
        return index % self.config.detection_interval == 0

    def update(self, timestamp_ms: int, detections: tuple[Detection, ...] | None) -> tuple[Track, ...]:
        if type(timestamp_ms) is not int or timestamp_ms <= self._last_ms:
            raise ValueError("Tracking timestamps must be strictly increasing, nonnegative milliseconds.")
        dt = (timestamp_ms - self._last_ms) / 1000 if self._last_ms >= 0 else 0.
        self._last_ms = timestamp_ms
        expired = []
        for track in self._tracks.values():
            track.observed = False
            if timestamp_ms - track.last_observed_ms > self.config.max_gap_ms:
                expired.append(track.id)
            elif track.motion is not None:
                track.motion.predict(dt)
        terminated = [self._terminate(i, timestamp_ms) for i in expired]
        if detections is not None:
            terminated.extend(self._associate(timestamp_ms, detections))
        self.terminated = tuple(terminated)
        for track in self._tracks.values():
            point = TrackPoint(timestamp_ms, track.detection.box if track.observed else track.box, track.observed)
            track.history.append(point)
        return tuple(track.snapshot(timestamp_ms) for track in self._tracks.values())

    def _terminate(self, track_id: int, timestamp_ms: int) -> Track:
        track = self._tracks.pop(track_id)
        track.state = "terminated"
        return track.snapshot(timestamp_ms)

    def _assign(self, tracks: list[_TrackState], detections: list[Detection], minimum: float):
        scores = np.zeros((len(tracks), len(detections)))
        for i, track in enumerate(tracks):
            box = track.box
            for j, detection in enumerate(detections):
                if track.detection.class_id == detection.class_id:
                    scores[i, j] = box.iou(detection.box)
        return assign(scores, minimum, greedy=self.config.mode == "greedy")

    def _observe(self, track: _TrackState, detection: Detection, timestamp_ms: int) -> None:
        track.observed = True
        track.detection = detection
        if track.motion is not None:
            track.motion.update(detection.box)
        track.last_observed_ms = timestamp_ms
        track.hits += 1
        if track.hits >= self.config.confirm_hits:
            track.state = "confirmed"

    def _associate(self, timestamp_ms: int, detections: tuple[Detection, ...]) -> list[Track]:
        tracks = list(self._tracks.values())
        high = [d for d in detections if d.confidence >= self.config.high_score]
        primary = self._assign(tracks, high, self.config.match_iou)
        matched_ids, matched_high = set(), set()
        for i, j in primary:
            self._observe(tracks[i], high[j], timestamp_ms)
            matched_ids.add(tracks[i].id)
            matched_high.add(j)

        if self.config.mode == "byte":
            low = [d for d in detections if self.config.low_score <= d.confidence < self.config.high_score]
            recoverable = [t for t in tracks if t.state == "confirmed" and t.id not in matched_ids]
            for i, j in self._assign(recoverable, low, self.config.low_match_iou):
                self._observe(recoverable[i], low[j], timestamp_ms)
                matched_ids.add(recoverable[i].id)

        terminated = []
        for track in tracks:
            if track.id in matched_ids:
                continue
            if track.state == "tentative":
                terminated.append(self._terminate(track.id, timestamp_ms))
            else:
                track.state = "lost"
        for j, detection in enumerate(high):
            if j in matched_high:
                continue
            track_id = self._next_id
            self._next_id += 1
            motion = None if self.config.mode == "greedy" else BoxKalman(detection.box)
            state = "confirmed" if self.config.confirm_hits == 1 else "tentative"
            self._tracks[track_id] = _TrackState(
                track_id, detection, state, timestamp_ms, deque(maxlen=self.config.history), motion
            )
        return terminated

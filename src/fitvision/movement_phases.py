"""Causal direction and dwell recognition for an explicitly selected exercise."""

from dataclasses import dataclass
from math import isfinite

PHASES = ("eccentric", "concentric", "transition", "pause", "rest", "unknown")


@dataclass(frozen=True, slots=True)
class PhaseConfig:
    speed_deg_s: float = 16.
    release_deg_s: float = 8.
    switch_ms: int = 90
    pause_ms: int = 240
    rest_ms: int = 650
    max_gap_ms: int = 220
    min_confidence: float = .60

    def __post_init__(self):
        if (not all(isfinite(v) for v in (self.speed_deg_s, self.release_deg_s))
                or not 0 < self.release_deg_s <= self.speed_deg_s
                or not 0 <= self.switch_ms < self.pause_ms <= self.rest_ms
                or self.max_gap_ms <= 0 or not 0 < self.min_confidence <= 1):
            raise ValueError("Invalid movement-phase configuration.")


@dataclass(frozen=True, slots=True)
class PhaseObservation:
    timestamp_ms: int
    label: str
    confidence: float
    angle_deg: float | None = None
    velocity_deg_s: float | None = None
    side: str | None = None


class PhaseRecognizer:
    def __init__(self, exercise: str, rest_angle: float, config: PhaseConfig = PhaseConfig()):
        self.exercise, self.rest_angle, self.config = exercise, rest_angle, config
        self._last = -1
        self._reset()

    def _reset(self):
        self.direction = None
        self.candidate = None
        self.since = None
        self.quiet = None
        self.side = None

    def update(self, time: int, angle: float | None, speed: float | None,
               confidence: float, side: str | None = None) -> PhaseObservation:
        if time <= self._last or time < 0:
            raise ValueError("Phase timestamps must strictly increase.")
        gap = self._last >= 0 and time - self._last > self.config.max_gap_ms
        self._last = time
        cfg = self.config
        if (angle is None or speed is None or not all(isfinite(v) for v in (angle, speed, confidence))
                or not cfg.min_confidence <= confidence <= 1 or not 0 <= angle <= 180):
            self._reset()
            return PhaseObservation(time, "unknown", 0.)
        if gap or (self.side is not None and self.side != side):
            self._reset()
            self.side = side
            return PhaseObservation(time, "unknown", 0.)
        self.side = side
        direction = "concentric" if (speed < 0) == (self.exercise == "bicep-curl") else "eccentric"
        limit = cfg.release_deg_s if self.direction == direction else cfg.speed_deg_s
        if abs(speed) >= limit:
            self.quiet = None
            if direction != self.candidate:
                self.candidate, self.since = direction, time
            if time - self.since >= cfg.switch_ms:
                self.direction = direction
            label = direction if self.direction == direction else "transition"
        else:
            self.candidate = self.since = None
            if self.quiet is None:
                self.quiet = time
            elapsed = time - self.quiet
            at_rest = (angle >= self.rest_angle - 12 if self.exercise != "shoulder-press"
                       else angle <= self.rest_angle + 12)
            if elapsed >= cfg.rest_ms and at_rest:
                self.direction = None
                label = "rest"
            elif elapsed >= cfg.pause_ms:
                label = "pause"
            else:
                label = "transition"
        return PhaseObservation(time, label, confidence, angle, speed, side)


def velocity_baseline(exercise: str, speed: float | None, threshold: float = 16.) -> str:
    """Framewise comparison with no dwell, transition or rest model."""
    if speed is None or not isfinite(speed):
        return "unknown"
    if abs(speed) < threshold:
        return "pause"
    return "concentric" if (speed < 0) == (exercise == "bicep-curl") else "eccentric"

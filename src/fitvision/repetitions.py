"""Causal exercise counting and per-repetition movement measurements."""

from collections.abc import Iterable
from dataclasses import dataclass, field
from enum import StrEnum
from math import isfinite
from typing import Protocol

from .exercises import ExerciseProfile
from .features import JOINT_TRIPLETS, FrameFeatures
from .pose import Landmark

SIDES = ("left", "right")


class Phase(StrEnum):
    UNKNOWN = "unknown"
    EXTENDED = "extended"
    CONTRACTING = "contracting"
    FLEXED = "flexed"
    RETURNING = "returning"


@dataclass(frozen=True, slots=True)
class RepEvent:
    exercise: str
    repetition: int
    measurement_side: str
    primary_joint: str
    secondary_joint: str
    start_ms: int
    turnover_ms: int
    end_ms: int
    duration_ms: int
    contraction_ms: int
    return_ms: int
    min_angle_deg: float
    max_angle_deg: float
    range_of_motion_deg: float
    secondary_min_deg: float | None
    secondary_max_deg: float | None
    secondary_range_of_motion_deg: float | None
    mean_asymmetry_deg: float | None
    asymmetry_samples: int
    valid_frames: int
    observed_frames: int
    measurement_coverage: float


@dataclass(frozen=True, slots=True)
class SessionSummary:
    exercise: str
    strategy: str
    first_timestamp_ms: int | None
    last_timestamp_ms: int | None
    observed_frames: int
    valid_frames: int
    measurement_coverage: float | None
    repetitions: int
    discarded_attempts: int
    tracking_resets: int
    final_phase: Phase
    unfinished_attempt: bool
    mean_rep_duration_ms: float | None
    mean_range_of_motion_deg: float | None


class Counter(Protocol):
    profile: ExerciseProfile
    phase: Phase
    repetitions: int
    measurement_side: str | None
    primary_angle: float | None
    secondary_angle: float | None

    def update(self, features: FrameFeatures, landmarks: Iterable[Landmark]) -> RepEvent | None: ...
    def summary(self) -> SessionSummary: ...


@dataclass(frozen=True, slots=True)
class _Angle:
    value: float
    visibility: float


def visible_joint_angles(
    joint: str, features: FrameFeatures, visibility: dict[int, float | None], min_visibility: float
) -> dict[str, _Angle]:
    angles = {}
    for side in SIDES:
        name = f"{side}_{joint}"
        measurement = features.joints.get(name)
        if measurement is None or measurement.smoothed_deg is None:
            continue
        angle = measurement.smoothed_deg
        if not 0 <= angle <= 180:
            continue
        scores = [visibility.get(index) for index in JOINT_TRIPLETS[name]]
        if all(score is not None and min_visibility <= score <= 1 for score in scores):
            angles[side] = _Angle(angle, min(scores))
    return angles


@dataclass(frozen=True, slots=True)
class _Reading:
    primary: float
    lower: float
    upper: float
    secondary: float | None
    asymmetry: float | None


@dataclass(frozen=True, slots=True)
class _Sample:
    timestamp: int
    frame_number: int
    reading: _Reading


@dataclass(slots=True)
class _Range:
    minimum: float | None = None
    maximum: float | None = None

    def add(self, value: float | None) -> None:
        if value is not None:
            self.minimum = value if self.minimum is None else min(self.minimum, value)
            self.maximum = value if self.maximum is None else max(self.maximum, value)

    @property
    def amplitude(self) -> float | None:
        if self.minimum is not None and self.maximum is not None:
            return self.maximum - self.minimum
        return None


@dataclass(slots=True)
class _Attempt:
    start: _Sample
    turnover_ms: int | None = None
    primary: _Range = field(default_factory=_Range)
    secondary: _Range = field(default_factory=_Range)
    asymmetry_total: float = 0
    asymmetry_samples: int = 0
    valid_frames: int = 0

    def record(self, reading: _Reading) -> None:
        self.valid_frames += 1
        self.primary.add(reading.primary)
        self.secondary.add(reading.secondary)
        if reading.asymmetry is not None:
            self.asymmetry_total += reading.asymmetry
            self.asymmetry_samples += 1


class RepCounter:
    """One counter per stream. Angle values and confidence must share a frame."""

    def __init__(self, profile: ExerciseProfile) -> None:
        self.profile = profile
        self.phase = Phase.UNKNOWN
        self.repetitions = 0
        self.measurement_side: str | None = None
        self.primary_angle: float | None = None
        self.secondary_angle: float | None = None
        self._start_phase = Phase(profile.starts_at)
        self._far_phase = Phase.FLEXED if self._start_phase == Phase.EXTENDED else Phase.EXTENDED
        self._first_ms: int | None = None
        self._last_ms: int | None = None
        self._last_valid_ms: int | None = None
        self._endpoint_since: int | None = None
        self._anchor: _Sample | None = None
        self._attempt: _Attempt | None = None
        self._frames = 0
        self._valid_frames = 0
        self._discarded = 0
        self._resets = 0
        self._duration_sum = 0
        self._range_sum = 0.0

    def update(self, features: FrameFeatures, landmarks: Iterable[Landmark]) -> RepEvent | None:
        timestamp = features.timestamp_ms
        if not isfinite(timestamp) or timestamp < 0 or (
            self._last_ms is not None and timestamp <= self._last_ms
        ):
            raise ValueError("Counter timestamps must be nonnegative and strictly increasing.")
        if self._first_ms is None:
            self._first_ms = timestamp
        self._last_ms = timestamp
        self._frames += 1
        self.primary_angle = self.secondary_angle = None

        if self.measurement_side is not None and (
            self._last_valid_ms is not None and timestamp - self._last_valid_ms > self.profile.max_gap_ms
        ):
            self._reset_tracking()
        if self._attempt and timestamp - self._attempt.start.timestamp > self.profile.max_duration_ms:
            self._discarded += 1
            self._clear_cycle()

        visibility = {point.index: point.visibility for point in landmarks}
        primary = visible_joint_angles(self.profile.primary_joint, features, visibility,
                                       self.profile.min_visibility)
        secondary = visible_joint_angles(self.profile.secondary_joint, features, visibility,
                                         self.profile.min_visibility)
        side = self.measurement_side or self._select_side(primary)
        reading = self._read(side, primary, secondary)
        if reading is None:
            self._endpoint_since = None
            return None

        self._valid_frames += 1
        self._last_valid_ms = timestamp
        self.primary_angle = reading.primary
        self.secondary_angle = reading.secondary
        sample = _Sample(timestamp, self._frames, reading)
        if self.phase == Phase.UNKNOWN:
            if self._at_endpoint(reading, self._start_phase):
                self.measurement_side = side
                self._arm(sample)
            return None
        return self._advance(sample)

    def summary(self) -> SessionSummary:
        return SessionSummary(
            exercise=self.profile.name,
            strategy=self.profile.strategy,
            first_timestamp_ms=self._first_ms,
            last_timestamp_ms=self._last_ms,
            observed_frames=self._frames,
            valid_frames=self._valid_frames,
            measurement_coverage=self._valid_frames / self._frames if self._frames else None,
            repetitions=self.repetitions,
            discarded_attempts=self._discarded,
            tracking_resets=self._resets,
            final_phase=self.phase,
            unfinished_attempt=self._attempt is not None,
            mean_rep_duration_ms=self._duration_sum / self.repetitions if self.repetitions else None,
            mean_range_of_motion_deg=self._range_sum / self.repetitions if self.repetitions else None,
        )

    def _select_side(self, angles: dict[str, _Angle]) -> str:
        if self.profile.strategy != "auto":
            return self.profile.strategy

        def priority(side: str) -> tuple[bool, float]:
            angle = angles[side]
            reading = _Reading(angle.value, angle.value, angle.value, None, None)
            return self._at_endpoint(reading, self._start_phase), angle.visibility
        return max(angles, key=priority, default="left")

    @staticmethod
    def _read(
        side: str, primary: dict[str, _Angle], secondary: dict[str, _Angle]
    ) -> _Reading | None:
        required = SIDES if side == "bilateral" else (side,)
        if any(name not in primary for name in required):
            return None
        values = [primary[name].value for name in required]
        other = [secondary[name].value for name in required if name in secondary]
        asymmetry = abs(primary["left"].value - primary["right"].value) if len(primary) == 2 else None
        return _Reading(
            sum(values) / len(values), min(values), max(values),
            sum(other) / len(other) if len(other) == len(required) else None, asymmetry,
        )

    def _at_endpoint(self, reading: _Reading, endpoint: Phase) -> bool:
        if endpoint == Phase.EXTENDED:
            return reading.lower >= self.profile.extension_deg
        return reading.upper <= self.profile.flexion_deg

    def _departed_endpoint(self, reading: _Reading, endpoint: Phase) -> bool:
        if endpoint == Phase.EXTENDED:
            return reading.primary <= self.profile.extension_deg - self.profile.hysteresis_deg
        return reading.primary >= self.profile.flexion_deg + self.profile.hysteresis_deg

    def _clear_cycle(self) -> None:
        self.phase = Phase.UNKNOWN
        self.measurement_side = None
        self._anchor = None
        self._attempt = None
        self._endpoint_since = None

    def _reset_tracking(self) -> None:
        self._resets += 1
        self._discarded += self._attempt is not None
        self._clear_cycle()

    def _arm(self, sample: _Sample) -> None:
        self.phase = self._start_phase
        self._anchor = sample
        self._attempt = None
        self._endpoint_since = None

    def _held_endpoint(self, sample: _Sample, phase: Phase) -> int | None:
        if not self._at_endpoint(sample.reading, phase):
            self._endpoint_since = None
            return None
        if self._endpoint_since is None:
            self._endpoint_since = sample.timestamp
        if sample.timestamp - self._endpoint_since >= self.profile.endpoint_hold_ms:
            return self._endpoint_since
        return None

    def _advance(self, sample: _Sample) -> RepEvent | None:
        if self.phase == self._start_phase:
            if not self._departed_endpoint(sample.reading, self._start_phase):
                self._anchor = sample
                return None
            assert self._anchor is not None
            self._attempt = _Attempt(self._anchor)
            self._attempt.record(self._anchor.reading)
            self.phase = Phase.CONTRACTING

        attempt = self._attempt
        assert attempt is not None
        attempt.record(sample.reading)
        if self.phase == Phase.CONTRACTING:
            if self._at_endpoint(sample.reading, self._start_phase):
                self._discarded += 1
                self._arm(sample)
            else:
                turnover = self._held_endpoint(sample, self._far_phase)
                if turnover is not None:
                    attempt.turnover_ms = turnover
                    self.phase = self._far_phase
                    self._endpoint_since = None
            return None
        if self.phase == self._far_phase:
            if not self._departed_endpoint(sample.reading, self._far_phase):
                return None
            self.phase = Phase.RETURNING
        if self._held_endpoint(sample, self._start_phase) is None:
            return None
        event = self._complete(attempt, sample)
        self._arm(sample)
        return event

    def _complete(self, attempt: _Attempt, sample: _Sample) -> RepEvent | None:
        duration = sample.timestamp - attempt.start.timestamp
        observed = sample.frame_number - attempt.start.frame_number + 1
        coverage = attempt.valid_frames / observed
        lo, hi, amplitude = attempt.primary.minimum, attempt.primary.maximum, attempt.primary.amplitude
        turnover, side = attempt.turnover_ms, self.measurement_side
        assert lo is not None and hi is not None and amplitude is not None
        assert turnover is not None and side is not None
        if (duration < self.profile.min_duration_ms or amplitude < self.profile.min_amplitude_deg
                or coverage < self.profile.min_coverage):
            self._discarded += 1
            return None

        self.repetitions += 1
        self._duration_sum += duration
        self._range_sum += amplitude
        return RepEvent(
            exercise=self.profile.name,
            repetition=self.repetitions,
            measurement_side=side,
            primary_joint=self.profile.primary_joint,
            secondary_joint=self.profile.secondary_joint,
            start_ms=attempt.start.timestamp,
            turnover_ms=turnover,
            end_ms=sample.timestamp,
            duration_ms=duration,
            contraction_ms=turnover - attempt.start.timestamp,
            return_ms=sample.timestamp - turnover,
            min_angle_deg=lo,
            max_angle_deg=hi,
            range_of_motion_deg=amplitude,
            secondary_min_deg=attempt.secondary.minimum,
            secondary_max_deg=attempt.secondary.maximum,
            secondary_range_of_motion_deg=attempt.secondary.amplitude,
            mean_asymmetry_deg=(
                attempt.asymmetry_total / attempt.asymmetry_samples if attempt.asymmetry_samples else None
            ),
            asymmetry_samples=attempt.asymmetry_samples,
            valid_frames=attempt.valid_frames,
            observed_frames=observed,
            measurement_coverage=coverage,
        )

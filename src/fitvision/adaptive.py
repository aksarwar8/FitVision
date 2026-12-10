"""Causal repetition detection from calibrated rest, velocity, and local extrema."""

import json
from collections.abc import Iterable
from copy import deepcopy
from dataclasses import dataclass, field, fields, replace
from math import expm1, isfinite
from pathlib import Path

from .exercises import ExerciseProfile
from .features import FrameFeatures
from .pose import Landmark
from .repetitions import SIDES, Phase, RepEvent, SessionSummary, _Angle, _Range, visible_joint_angles


@dataclass(frozen=True, slots=True)
class AdaptiveConfig:
    min_cycle_amplitude_deg: float = 24.0
    onset_displacement_deg: float = 5.0
    onset_speed_deg_s: float = 18.0
    onset_hold_ms: float = 65.0
    reversal_displacement_deg: float = 5.0
    reversal_speed_deg_s: float = 14.0
    reversal_hold_ms: float = 65.0
    rest_band_deg: float = 12.0
    rest_speed_deg_s: float = 14.0
    rest_hold_ms: float = 100.0
    rest_angle_deg: float | None = None
    confidence_ms: float = 220.0
    handoff_angle_deg: float = 12.0
    handoff_speed_deg_s: float = 50.0
    handoff_hold_ms: float = 100.0

    def __post_init__(self) -> None:
        for item in fields(self):
            value = getattr(self, item.name)
            if item.name == "rest_angle_deg" and value is None:
                continue
            if type(value) not in (int, float) or not isfinite(value) or value < 0:
                raise ValueError(f"{item.name} must be a finite, nonnegative number.")
        if self.rest_angle_deg is not None and self.rest_angle_deg > 180:
            raise ValueError("rest_angle_deg must be at most 180.")
        if not 0 < max(self.onset_displacement_deg, self.reversal_displacement_deg,
                       self.rest_band_deg) < self.min_cycle_amplitude_deg <= 180:
            raise ValueError("Cycle amplitude must exceed the displacement and rest thresholds.")
        if min(self.onset_displacement_deg, self.reversal_displacement_deg, self.rest_band_deg,
               self.rest_speed_deg_s, self.reversal_speed_deg_s, self.confidence_ms) <= 0:
            raise ValueError("Displacement, rest, reversal speed, and confidence constants must be positive.")
        if self.onset_speed_deg_s <= self.rest_speed_deg_s:
            raise ValueError("Onset speed must exceed the rest speed.")


ADAPTIVE_PRESETS = {
    "bicep-curl": AdaptiveConfig(min_cycle_amplitude_deg=24),
    "squat": AdaptiveConfig(min_cycle_amplitude_deg=23),
    "shoulder-press": AdaptiveConfig(min_cycle_amplitude_deg=22),
}


def load_adaptive_config(exercise: str, path: Path | None = None) -> AdaptiveConfig:
    config = ADAPTIVE_PRESETS[exercise]
    if path is None:
        return config
    with path.open(encoding="utf-8") as stream:
        overrides = json.load(stream)
    if not isinstance(overrides, dict):
        raise ValueError("Adaptive configuration must be a JSON object.")
    try:
        return replace(config, **overrides)
    except TypeError as exc:
        raise ValueError(f"Invalid adaptive configuration: {exc}") from exc


@dataclass(frozen=True, slots=True)
class AdaptiveRepEvent(RepEvent):
    range_target_met: bool
    side_switches: int
    confirmed_ms: int


@dataclass(frozen=True, slots=True)
class AdaptiveSessionSummary(SessionSummary):
    range_target_repetitions: int
    side_switches: int
    mean_confirmation_delay_ms: float | None


@dataclass(frozen=True, slots=True)
class _Tick:
    time: int
    number: int
    side: str
    angle: float
    speed: float | None
    secondary: float | None
    asymmetry: float | None
    targets: int


@dataclass(slots=True)
class _Cycle:
    start: _Tick
    peak: _Tick
    primary: _Range = field(default_factory=_Range)
    secondary: _Range = field(default_factory=_Range)
    samples: int = 0
    asymmetry_samples: int = 0
    asymmetry_total: float = 0.0
    side_switches: int = 0
    last_side: str | None = None
    targets_by_side: dict[str, int] = field(default_factory=dict)

    def record(self, tick: _Tick) -> None:
        self.samples += 1
        self.primary.add(tick.angle)
        self.secondary.add(tick.secondary)
        if tick.asymmetry is not None:
            self.asymmetry_samples += 1
            self.asymmetry_total += tick.asymmetry
        if self.last_side is not None and tick.side != self.last_side:
            self.side_switches += 1
        self.last_side = tick.side
        self.targets_by_side[tick.side] = self.targets_by_side.get(tick.side, 0) | tick.targets


class _SideTracker:
    """Track confidence and certify a handoff using jointly observed samples."""

    def __init__(self, profile: ExerciseProfile, config: AdaptiveConfig) -> None:
        self.profile = profile
        self.config = config
        self.side: str | None = None
        self.confidence = dict.fromkeys(SIDES, 0.0)
        self.previous_ms: int | None = None
        self.overlap_since: int | None = None
        self.overlap_certified = False

    def clear_lock(self) -> None:
        self.side = None
        self.overlap_since = None
        self.overlap_certified = False

    def select(
        self, now: int, angles: dict[str, _Angle], velocities: dict[str, float | None],
        previous: _Tick | None, moving: bool,
    ) -> str | None:
        if self.profile.strategy != "auto":
            self.side = self.profile.strategy
            return self.side

        config = self.config
        elapsed = now - self.previous_ms if self.previous_ms is not None else None
        alpha = 1.0 if elapsed is None else -expm1(-elapsed / config.confidence_ms)
        for side in SIDES:
            score = angles[side].visibility if side in angles else 0.0
            self.confidence[side] += alpha * (score - self.confidence[side])

        certified = self.overlap_certified
        left_speed, right_speed = (velocities.get(side) for side in SIDES)
        if (len(angles) == 2 and left_speed is not None and right_speed is not None
                and elapsed is not None and elapsed <= self.profile.max_gap_ms
                and abs(angles["left"].value - angles["right"].value) <= config.handoff_angle_deg
                and abs(left_speed - right_speed) <= config.handoff_speed_deg_s):
            if self.overlap_since is None:
                self.overlap_since = now
            self.overlap_certified = now - self.overlap_since >= config.handoff_hold_ms
        else:
            self.overlap_since = None
            self.overlap_certified = False

        if self.side is None:
            self.side = max(angles, key=self.confidence.__getitem__, default=None)
        elif previous is not None and previous.time == self.previous_ms:
            alternate = "right" if self.side == "left" else "left"
            if self.side not in angles and alternate in angles and certified and elapsed is not None:
                jump_limit = config.handoff_angle_deg + config.handoff_speed_deg_s * elapsed / 1000
                if (velocities.get(alternate) is not None
                        and abs(angles[alternate].value - previous.angle) <= jump_limit):
                    self.side = alternate
            elif (not moving and self.overlap_certified and alternate in angles
                  and self.confidence[alternate] > self.confidence[self.side] + 0.1):
                self.side = alternate
        self.previous_ms = now
        return self.side


class AdaptiveRepCounter:
    """Count observed away-and-back cycles and assess range targets separately."""

    def __init__(self, profile: ExerciseProfile, config: AdaptiveConfig | None = None) -> None:
        self.profile = profile
        self.config = config or ADAPTIVE_PRESETS[profile.name]
        self.phase = Phase.UNKNOWN
        self.repetitions = 0
        self.measurement_side: str | None = None
        self.primary_angle: float | None = None
        self.secondary_angle: float | None = None
        self._start_phase = Phase(profile.starts_at)
        self._direction = -1 if self._start_phase == Phase.EXTENDED else 1
        self._tracker = _SideTracker(profile, self.config)
        self._first_ms: int | None = None
        self._last_ms: int | None = None
        self._last: _Tick | None = None
        self._rest_angle: float | None = None
        self._stable: _Tick | None = None
        self._onset_ms: int | None = None
        self._reverse_ms: int | None = None
        self._end: tuple[_Tick, _Cycle] | None = None
        self._cycle: _Cycle | None = None
        self._frames = self._valid = self._discarded = self._resets = self._switches = 0
        self._duration_sum = self._delay_sum = self._targets_met = 0
        self._amplitude_sum = 0.0

    def update(self, features: FrameFeatures, landmarks: Iterable[Landmark]) -> AdaptiveRepEvent | None:
        now = features.timestamp_ms
        if not isfinite(now) or now < 0 or (self._last_ms is not None and now <= self._last_ms):
            raise ValueError("Counter timestamps must be nonnegative and strictly increasing.")
        if self._first_ms is None:
            self._first_ms = now
        self._last_ms = now
        self._frames += 1
        self.primary_angle = self.secondary_angle = None
        if self._last is not None and now - self._last.time > self.profile.max_gap_ms:
            self._reset(tracking=True)
        if self._cycle is not None and now - self._cycle.start.time > self.profile.max_duration_ms:
            self._reset(tracking=False)

        tick = self._measure(features, landmarks)
        previous = self._last
        if tick is None:
            self._clear_confirmation()
            if self.phase == self._start_phase:
                self._cycle = None
            return None

        if previous is not None and previous.side != tick.side:
            self._switches += 1
        self._last = tick
        self._valid += 1
        self.primary_angle, self.secondary_angle = tick.angle, tick.secondary
        if self.phase == Phase.UNKNOWN:
            self._calibrate(tick)
            return None
        if self.phase == self._start_phase:
            self._detect_onset(tick, previous)
            return None
        return self._advance(tick)

    def _measure(self, features: FrameFeatures, landmarks: Iterable[Landmark]) -> _Tick | None:
        profile = self.profile
        confidence = {point.index: point.visibility for point in landmarks}
        angles = visible_joint_angles(profile.primary_joint, features, confidence, profile.min_visibility)
        speeds = {side: features.joints[f"{side}_{profile.primary_joint}"].velocity_deg_s
                  for side in angles}
        speeds = {side: v if v is not None and isfinite(v) else None for side, v in speeds.items()}
        side = self._tracker.select(features.timestamp_ms, angles, speeds, self._last,
                                    self._cycle is not None)
        self.measurement_side = side
        if side is None:
            return None
        required = SIDES if side == "bilateral" else (side,)
        if any(name not in angles for name in required):
            return None
        primary = [angles[name].value for name in required]
        velocity = [speeds[name] for name in required]
        consecutive = self._last is not None and self._last.number == self._frames - 1
        speed = (sum(velocity) / len(required) * self._direction
                 if consecutive and all(v is not None for v in velocity) else None)
        secondary = visible_joint_angles(profile.secondary_joint, features, confidence, profile.min_visibility)
        other = (sum(secondary[name].value for name in required) / len(required)
                 if all(name in secondary for name in required) else None)
        asymmetry = abs(angles["left"].value - angles["right"].value) if len(angles) == 2 else None
        extension = min(primary) >= profile.extension_deg
        flexion = max(primary) <= profile.flexion_deg
        return _Tick(features.timestamp_ms, self._frames, side, sum(primary) / len(required),
                     speed, other, asymmetry, int(extension) | (int(flexion) << 1))

    def _clear_confirmation(self) -> None:
        self._stable = self._end = None
        self._onset_ms = self._reverse_ms = None

    def _reset(self, *, tracking: bool) -> None:
        self._resets += tracking
        self._discarded += self._cycle is not None and self.phase != self._start_phase
        self.phase = Phase.UNKNOWN
        self._rest_angle = None
        self._last = None
        self._cycle = None
        self._tracker.clear_lock()
        self._clear_confirmation()

    def _quiet(self, tick: _Tick) -> bool:
        return tick.speed is not None and abs(tick.speed) <= self.config.rest_speed_deg_s

    def _calibrate(self, tick: _Tick) -> None:
        config = self.config
        target = config.rest_angle_deg
        if not self._quiet(tick) or (target is not None and abs(tick.angle - target) > config.rest_band_deg):
            self._stable = None
            return
        if self._stable is None or abs(tick.angle - self._stable.angle) > config.rest_band_deg:
            self._stable = tick
        if tick.time - self._stable.time >= config.rest_hold_ms:
            self._rest_angle = tick.angle if target is None else target
            self.phase = self._start_phase
            self._stable = None

    def _detect_onset(self, tick: _Tick, previous: _Tick | None) -> None:
        config = self.config
        assert self._rest_angle is not None
        departure = self._direction * (tick.angle - self._rest_angle)
        if (self._cycle is None and tick.speed is not None and tick.speed >= config.onset_speed_deg_s
                and previous is not None):
            self._cycle = _Cycle(previous, tick)
            self._cycle.record(previous)
            self._onset_ms = tick.time

        if self._cycle is not None:
            if tick.speed is None or tick.speed <= config.rest_speed_deg_s:
                self._cycle = None
                self._onset_ms = None
            else:
                self._cycle.record(tick)
                self._cycle.peak = tick
                assert self._onset_ms is not None
                if (departure >= config.onset_displacement_deg
                        and tick.time - self._onset_ms >= config.onset_hold_ms):
                    self.phase = Phase.CONTRACTING
                return

        if (previous is not None and config.rest_angle_deg is None
                and self._quiet(tick) and abs(departure) <= config.rest_band_deg):
            alpha = -expm1(-(tick.time - previous.time) / 500)
            self._rest_angle += alpha * (tick.angle - self._rest_angle)

    def _advance(self, tick: _Tick) -> AdaptiveRepEvent | None:
        cycle, config = self._cycle, self.config
        assert cycle is not None and self._rest_angle is not None
        cycle.record(tick)
        if self._direction * (tick.angle - cycle.peak.angle) > 0:
            cycle.peak = tick
            self._reverse_ms = None
            self._end = None
            self.phase = Phase.CONTRACTING
        if self.phase == Phase.CONTRACTING:
            retreat = self._direction * (cycle.peak.angle - tick.angle)
            if tick.speed is None or tick.speed > -config.reversal_speed_deg_s:
                self._reverse_ms = None
                return None
            if self._reverse_ms is None:
                self._reverse_ms = tick.time
            if retreat < config.reversal_displacement_deg or tick.time - self._reverse_ms < config.reversal_hold_ms:
                return None
            excursion = self._direction * (cycle.peak.angle - self._rest_angle)
            if excursion < config.min_cycle_amplitude_deg:
                self._discarded += 1
                self._arm()
                return None
            self.phase = Phase.RETURNING

        if not self._quiet(tick) or abs(tick.angle - self._rest_angle) > config.rest_band_deg:
            self._end = None
            return None
        if self._end is None:
            self._end = (tick, deepcopy(cycle))
        end, evidence = self._end
        if tick.time - end.time < config.rest_hold_ms:
            return None
        event = self._complete(end, evidence, tick.time)
        if config.rest_angle_deg is None:
            self._rest_angle = tick.angle
        self._arm()
        return event

    def _arm(self) -> None:
        self._cycle = None
        self.phase = self._start_phase
        self._clear_confirmation()

    def _complete(self, end: _Tick, cycle: _Cycle, confirmed: int) -> AdaptiveRepEvent | None:
        start, peak = cycle.start, cycle.peak
        duration = end.time - start.time
        frames = end.number - start.number + 1
        coverage = cycle.samples / frames
        amplitude = cycle.primary.amplitude
        assert cycle.primary.minimum is not None and cycle.primary.maximum is not None
        assert amplitude is not None
        if (duration < self.profile.min_duration_ms or amplitude < self.config.min_cycle_amplitude_deg
                or coverage < self.profile.min_coverage):
            self._discarded += 1
            return None
        target_met = 3 in cycle.targets_by_side.values()
        self.repetitions += 1
        self._targets_met += target_met
        self._duration_sum += duration
        self._amplitude_sum += amplitude
        self._delay_sum += confirmed - end.time
        return AdaptiveRepEvent(
            exercise=self.profile.name, repetition=self.repetitions,
            measurement_side=start.side, primary_joint=self.profile.primary_joint,
            secondary_joint=self.profile.secondary_joint, start_ms=start.time, turnover_ms=peak.time,
            end_ms=end.time, duration_ms=duration, contraction_ms=peak.time - start.time,
            return_ms=end.time - peak.time, min_angle_deg=cycle.primary.minimum,
            max_angle_deg=cycle.primary.maximum, range_of_motion_deg=amplitude,
            secondary_min_deg=cycle.secondary.minimum, secondary_max_deg=cycle.secondary.maximum,
            secondary_range_of_motion_deg=cycle.secondary.amplitude,
            mean_asymmetry_deg=(cycle.asymmetry_total / cycle.asymmetry_samples
                                if cycle.asymmetry_samples else None),
            asymmetry_samples=cycle.asymmetry_samples, valid_frames=cycle.samples,
            observed_frames=frames, measurement_coverage=coverage, range_target_met=target_met,
            side_switches=cycle.side_switches, confirmed_ms=confirmed,
        )

    def summary(self) -> AdaptiveSessionSummary:
        n = self.repetitions
        return AdaptiveSessionSummary(
            exercise=self.profile.name, strategy=self.profile.strategy,
            first_timestamp_ms=self._first_ms, last_timestamp_ms=self._last_ms,
            observed_frames=self._frames, valid_frames=self._valid,
            measurement_coverage=self._valid / self._frames if self._frames else None,
            repetitions=n, discarded_attempts=self._discarded, tracking_resets=self._resets,
            final_phase=self.phase, unfinished_attempt=self._cycle is not None,
            mean_rep_duration_ms=self._duration_sum / n if n else None,
            mean_range_of_motion_deg=self._amplitude_sum / n if n else None,
            range_target_repetitions=self._targets_met, side_switches=self._switches,
            mean_confirmation_delay_ms=self._delay_sum / n if n else None,
        )

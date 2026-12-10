"""Exercise profiles and configuration shared by the counter and CLI."""

import json
from dataclasses import dataclass, replace
from math import isfinite
from pathlib import Path

from .features import JOINT_TYPES

STRATEGIES = ("auto", "left", "right", "bilateral")


@dataclass(frozen=True, slots=True)
class ExerciseProfile:
    name: str
    primary_joint: str
    secondary_joint: str
    flexion_deg: float
    extension_deg: float
    min_amplitude_deg: float
    min_duration_ms: float
    starts_at: str = "extended"
    strategy: str = "auto"
    min_visibility: float = 0.5
    hysteresis_deg: float = 8.0
    endpoint_hold_ms: float = 65.0
    max_gap_ms: float = 250.0
    max_duration_ms: float = 12_000.0
    min_coverage: float = 0.65

    def __post_init__(self) -> None:
        if self.primary_joint not in JOINT_TYPES or self.secondary_joint not in JOINT_TYPES:
            raise ValueError("Profile joint names must be elbow, shoulder, hip, knee or ankle.")
        if self.primary_joint == self.secondary_joint:
            raise ValueError("Primary and secondary joints must differ.")
        if self.starts_at not in ("extended", "flexed") or self.strategy not in STRATEGIES:
            raise ValueError("Invalid cycle start or measurement strategy.")
        numbers = (
            self.flexion_deg, self.extension_deg, self.min_amplitude_deg, self.min_duration_ms,
            self.min_visibility, self.hysteresis_deg, self.endpoint_hold_ms, self.max_gap_ms,
            self.max_duration_ms, self.min_coverage,
        )
        if any(type(value) not in (float, int) or not isfinite(value) for value in numbers):
            raise ValueError("Profile thresholds must be finite numbers.")
        if not 0 <= self.flexion_deg < self.extension_deg <= 180:
            raise ValueError("Expected 0 <= flexion_deg < extension_deg <= 180.")
        if not 0 < 2 * self.hysteresis_deg < self.extension_deg - self.flexion_deg:
            raise ValueError("Hysteresis must be positive and leave space between endpoint bands.")
        if not 0 < self.min_amplitude_deg <= 180:
            raise ValueError("Minimum amplitude must be in (0, 180] degrees.")
        if not 0 < self.min_duration_ms <= self.max_duration_ms:
            raise ValueError("Expected 0 < min_duration_ms <= max_duration_ms.")
        if self.endpoint_hold_ms < 0 or self.max_gap_ms <= 0:
            raise ValueError("Endpoint hold must be nonnegative and maximum gap positive.")
        if not (0 <= self.min_visibility <= 1 and 0 <= self.min_coverage <= 1):
            raise ValueError("Visibility and coverage must be fractions in [0, 1].")


PROFILES = {
    "bicep-curl": ExerciseProfile("bicep-curl", "elbow", "shoulder", 75, 145, 55, 550),
    "squat": ExerciseProfile("squat", "hip", "knee", 95, 148, 45, 650),
    "shoulder-press": ExerciseProfile(
        "shoulder-press", "elbow", "shoulder", 110, 152, 40, 550, starts_at="flexed",
    ),
}


def load_profile(
    exercise: str, overrides_path: Path | None = None, strategy: str | None = None
) -> ExerciseProfile:
    profile = PROFILES[exercise]
    if overrides_path is not None:
        with overrides_path.open(encoding="utf-8") as file:
            overrides = json.load(file)
        if not isinstance(overrides, dict) or "name" in overrides:
            raise ValueError("Profile overrides must be a JSON object without a name field.")
        try:
            profile = replace(profile, **overrides)
        except TypeError as exc:
            raise ValueError(f"Invalid profile override: {exc}") from exc
    return replace(profile, strategy=strategy) if strategy is not None else profile

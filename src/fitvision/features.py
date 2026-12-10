"""Causal joint-angle features from estimator-independent landmark records."""

from collections.abc import Iterable
from dataclasses import dataclass
from math import expm1, isfinite

import numpy as np

from .geometry import joint_angles_degrees, normalized_to_pixels
from .pose import Landmark

# Each triplet is (first landmark, vertex, last landmark) in BlazePose order.
JOINT_TRIPLETS = {
    "left_elbow": (11, 13, 15), "right_elbow": (12, 14, 16),
    "left_shoulder": (23, 11, 13), "right_shoulder": (24, 12, 14),
    "left_hip": (11, 23, 25), "right_hip": (12, 24, 26),
    "left_knee": (23, 25, 27), "right_knee": (24, 26, 28),
    "left_ankle": (25, 27, 31), "right_ankle": (26, 28, 32),
}
JOINT_TYPES = ("elbow", "shoulder", "hip", "knee", "ankle")
LANDMARK_COUNT = 33
_TRIPLET_INDICES = np.array(list(JOINT_TRIPLETS.values()))


@dataclass(frozen=True, slots=True)
class FeatureConfig:
    min_visibility: float = 0.5
    min_presence: float = 0.5
    smoothing_ms: float = 150.0
    max_gap_ms: float = 250.0

    def __post_init__(self) -> None:
        if not (0 <= self.min_visibility <= 1 and 0 <= self.min_presence <= 1):
            raise ValueError("Feature confidence thresholds must be between 0 and 1.")
        if not isfinite(self.smoothing_ms) or self.smoothing_ms < 0:
            raise ValueError("Smoothing time constant must be finite and nonnegative.")
        if not isfinite(self.max_gap_ms) or self.max_gap_ms < 0:
            raise ValueError("Maximum gap must be finite and nonnegative.")


@dataclass(frozen=True, slots=True)
class JointMeasurement:
    raw_deg: float | None
    smoothed_deg: float | None
    velocity_deg_s: float | None


@dataclass(frozen=True, slots=True)
class FrameFeatures:
    frame_index: int
    timestamp_ms: int
    joints: dict[str, JointMeasurement]
    landmark_valid: tuple[bool, ...]
    asymmetry_deg: dict[str, float | None]


@dataclass(frozen=True, slots=True)
class _JointState:
    timestamp_ms: int
    smoothed_deg: float


class FeatureExtractor:
    """Maintain one EMA and last valid timestamp per joint for a single stream."""

    def __init__(self, config: FeatureConfig = FeatureConfig()) -> None:
        self.config = config
        self._state: dict[str, _JointState] = {}
        self._last_timestamp_ms: int | None = None

    def extract(
        self, frame_index: int, timestamp_ms: int, landmarks: Iterable[Landmark],
        width: int, height: int,
    ) -> FrameFeatures:
        if not isfinite(timestamp_ms) or timestamp_ms < 0 or (
            self._last_timestamp_ms is not None and timestamp_ms <= self._last_timestamp_ms
        ):
            raise ValueError("Feature timestamps must be nonnegative and strictly increasing.")

        xy = np.full((LANDMARK_COUNT, 2), np.nan)
        for point in landmarks:
            if not 0 <= point.index < LANDMARK_COUNT:
                continue
            if point.visibility is None or not self.config.min_visibility <= point.visibility <= 1:
                continue
            if point.presence is not None and not self.config.min_presence <= point.presence <= 1:
                continue
            xy[point.index] = (point.x, point.y)
        pixels = normalized_to_pixels(xy, width, height)
        validity = tuple(np.isfinite(pixels).all(axis=1).tolist())
        angles = joint_angles_degrees(pixels[_TRIPLET_INDICES])

        joints = {}
        for name, angle in zip(JOINT_TRIPLETS, angles, strict=True):
            joints[name] = self._update_joint(name, timestamp_ms, float(angle))
        asymmetry = {}
        for name in JOINT_TYPES:
            left = joints[f"left_{name}"].smoothed_deg
            right = joints[f"right_{name}"].smoothed_deg
            asymmetry[name] = abs(left - right) if left is not None and right is not None else None
        self._last_timestamp_ms = timestamp_ms
        return FrameFeatures(frame_index, timestamp_ms, joints, validity, asymmetry)

    def _update_joint(self, name: str, timestamp_ms: int, angle: float) -> JointMeasurement:
        previous = self._state.get(name)
        if previous is not None and timestamp_ms - previous.timestamp_ms > self.config.max_gap_ms:
            self._state.pop(name)
            previous = None
        if not isfinite(angle):
            return JointMeasurement(None, None, None)

        smoothed = angle
        velocity = None
        if previous is not None:
            elapsed_ms = timestamp_ms - previous.timestamp_ms
            tau = self.config.smoothing_ms
            alpha = -expm1(-elapsed_ms / tau) if tau else 1.0
            delta = alpha * (angle - previous.smoothed_deg)
            smoothed = previous.smoothed_deg + delta
            velocity = delta * 1000 / elapsed_ms
        self._state[name] = _JointState(timestamp_ms, smoothed)
        return JointMeasurement(angle, smoothed, velocity)

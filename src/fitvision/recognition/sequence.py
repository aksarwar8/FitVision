"""Shared causal feature vectors and timestamp grid for training and inference."""

from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ..features import JOINT_TRIPLETS, FrameFeatures
from ..geometry import MIN_LENGTH, normalized_to_pixels
from ..pose import Landmark

CLASSES = ("bicep-curl", "squat", "shoulder-press", "idle-other")
FEATURE_VERSION = 1
BODY_POINTS = tuple(range(11, 17)) + tuple(range(23, 29))
JOINTS = tuple(JOINT_TRIPLETS)
FEATURE_COUNT = 2 * (len(JOINTS) + len(BODY_POINTS))
Vector = NDArray[np.float32]


def frame_vector(
    features: FrameFeatures, landmarks: Iterable[Landmark], width: int, height: int
) -> Vector:
    values = np.full(FEATURE_COUNT, np.nan, dtype=np.float32)
    for i, name in enumerate(JOINTS):
        joint = features.joints.get(name)
        if joint is not None:
            if joint.smoothed_deg is not None:
                values[i] = joint.smoothed_deg
            if joint.velocity_deg_s is not None:
                values[i + len(JOINTS)] = joint.velocity_deg_s

    by_index = {point.index: point for point in landmarks}
    xy = np.full((len(BODY_POINTS), 2), np.nan)
    for i, index in enumerate(BODY_POINTS):
        if features.landmark_valid[index] and index in by_index:
            point = by_index[index]
            xy[i] = point.x, point.y
    xy = normalized_to_pixels(xy, width, height)
    hips = xy[6:8]
    torso = np.linalg.norm(xy[:2] - hips, axis=1)
    lengths = torso[np.isfinite(torso) & (torso > MIN_LENGTH)]
    if np.isfinite(hips).all() and lengths.size:
        values[2 * len(JOINTS):] = ((xy - hips.mean(axis=0)) / np.median(lengths)).ravel()
    values[~np.isfinite(values)] = np.nan
    return values


@dataclass(frozen=True, slots=True)
class WindowSpec:
    frames: int = 20
    step_ms: int = 100
    hop: int = 5
    max_age_ms: int = 150

    def __post_init__(self) -> None:
        for name, minimum, maximum in (
            ("frames", 2, 600), ("step_ms", 1, 1000),
            ("hop", 1, 600), ("max_age_ms", 0, 1000),
        ):
            value = getattr(self, name)
            if type(value) is not int or not minimum <= value <= maximum:
                raise ValueError(f"{name} must be an integer between {minimum} and {maximum}.")

    @property
    def span_ms(self) -> int:
        return (self.frames - 1) * self.step_ms


@dataclass(frozen=True, slots=True)
class Window:
    start_ms: int
    end_ms: int
    values: Vector


class CausalWindows:
    """Grid samples use the most recent observed row at or before each timestamp."""

    def __init__(self, spec: WindowSpec, feature_count: int = FEATURE_COUNT) -> None:
        if feature_count < 1:
            raise ValueError("Recognition requires at least one feature.")
        self.spec = spec
        self.feature_count = feature_count
        self._rows: deque[Vector] = deque(maxlen=spec.frames)
        self._next = 0
        self._samples = 0
        self._last_ms: int | None = None
        self._last_row: Vector | None = None
        self._missing = np.full(feature_count, np.nan, dtype=np.float32)

    def push(self, timestamp_ms: int, row: Vector) -> list[Window]:
        last = self._last_ms
        if timestamp_ms < 0 or (last is not None and timestamp_ms <= last):
            raise ValueError("Window timestamps must be nonnegative and strictly increasing.")
        if row.shape != (self.feature_count,):
            raise ValueError(f"Expected {self.feature_count} recognition features.")
        if last is None or timestamp_ms - last > self.spec.span_ms + self.spec.max_age_ms:
            self._rows.clear()
            self._samples = 0
            self._next = timestamp_ms
        windows = []
        while self._next <= timestamp_ms:
            if self._next == timestamp_ms:
                sample = row
            elif last is not None and self._next - last <= self.spec.max_age_ms:
                sample = self._last_row
            else:
                sample = self._missing
            self._rows.append(sample)
            self._samples += 1
            if self._samples >= self.spec.frames and (self._samples - self.spec.frames) % self.spec.hop == 0:
                windows.append(Window(self._next - self.spec.span_ms, self._next, np.stack(self._rows)))
            self._next += self.spec.step_ms
        self._last_ms, self._last_row = timestamp_ms, row
        return windows


@dataclass(frozen=True, slots=True)
class FeatureScale:
    mean: Vector
    std: Vector

    @classmethod
    def fit(cls, windows: Vector) -> "FeatureScale":
        observed = np.isfinite(windows)
        axes = tuple(range(windows.ndim - 1))
        counts = observed.sum(axis=axes).clip(min=1)
        means = np.where(observed, windows, 0).sum(axis=axes, dtype=np.float64) / counts
        squares = np.where(observed, (windows - means) ** 2, 0).sum(axis=axes) / counts
        return cls(means.astype(np.float32), np.maximum(np.sqrt(squares), 1e-3).astype(np.float32))

    def encode(self, values: Vector) -> Vector:
        mask = np.isfinite(values)
        normalized = np.where(mask, np.clip((values - self.mean) / self.std, -8, 8), 0)
        return np.concatenate((normalized, mask), axis=-1).astype(np.float32, copy=False)


def aggregate(encoded: Vector) -> Vector:
    """Mask-aware means, variability, extrema, and observation fraction per channel."""
    data, mask = np.split(encoded, 2, axis=-1)
    valid = mask.astype(bool)
    count = mask.sum(axis=-2).clip(min=1)
    mean = np.where(valid, data, 0).sum(axis=-2) / count
    std = np.sqrt(np.where(valid, (data - mean[..., None, :]) ** 2, 0).sum(axis=-2) / count)
    lo = np.where(valid, data, np.inf).min(axis=-2)
    hi = np.where(valid, data, -np.inf).max(axis=-2)
    return np.concatenate((mean, std, np.where(np.isfinite(lo), lo, 0),
                           np.where(np.isfinite(hi), hi, 0), mask.mean(axis=-2)), axis=-1)

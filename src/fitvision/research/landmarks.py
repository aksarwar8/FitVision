"""Experimental ROI, causal filtering and offline landmark reconstruction."""

from dataclasses import dataclass, replace
from math import exp, pi
from time import perf_counter_ns

import numpy as np

from fitvision.movement_geometry import point_confidence
from fitvision.pose import Landmark, PoseResult
from fitvision.video import VideoFrame

BODY = frozenset(range(11, 33))
TORSO = frozenset((11, 12, 23, 24))


@dataclass(frozen=True, slots=True)
class LandmarkConfig:
    confidence: float = .55
    max_gap_ms: int = 180
    cutoff: float = 1.25
    beta: float = 5.
    process_noise: float = .08
    measurement_noise: float = .002

    def __post_init__(self):
        if (not 0 < self.confidence <= 1 or self.max_gap_ms < 1
                or not np.isfinite((self.cutoff, self.beta, self.process_noise, self.measurement_noise)).all()
                or min(self.cutoff, self.process_noise, self.measurement_noise) <= 0 or self.beta < 0):
            raise ValueError("Invalid landmark filter configuration.")


def valid(point, threshold):
    return (point_confidence(point) >= threshold and np.isfinite((point.x, point.y, point.z)).all()
            and 0 <= point.x <= 1 and 0 <= point.y <= 1)


@dataclass(slots=True)
class _State:
    time: int
    position: np.ndarray
    velocity: np.ndarray
    raw: np.ndarray
    covariance: np.ndarray


class LandmarkFilter:
    """One causal stage. Low-confidence measurements remain missing."""

    def __init__(self, mode: str, config: LandmarkConfig = LandmarkConfig()):
        if mode not in ("confidence", "one-euro", "kalman", "fusion"):
            raise ValueError("Unknown causal landmark filter.")
        self.mode, self.config = mode, config
        self.states = {}
        self.time = -1

    def update(self, time: int, pose: PoseResult) -> PoseResult:
        if time <= self.time:
            raise ValueError("Landmark timestamps must strictly increase.")
        self.time = time
        cfg = self.config
        self.states = {i: state for i, state in self.states.items() if time - state.time <= cfg.max_gap_ms}
        output = []
        for point in pose.landmarks:
            if not valid(point, cfg.confidence):
                continue
            if self.mode == "confidence":
                output.append(point)
                continue
            z = np.asarray((point.x, point.y, point.z))
            state = self.states.get(point.index)
            quality = point_confidence(point)
            if state is None:
                state = _State(time, z, np.zeros(3), z, np.diag([cfg.measurement_noise, .1]))
            else:
                dt = (time - state.time) / 1000
                derivative = (z - state.raw) / dt
                if self.mode == "one-euro":
                    # Standard low-pass alpha for a cutoff frequency in Hz.
                    derivative_weight = 1 / (1 + 1 / (2 * pi * dt))
                    velocity = state.velocity + derivative_weight * (derivative - state.velocity)
                    cutoff = cfg.cutoff + cfg.beta * abs(velocity)
                    weight = 1 / (1 + 1 / (2 * pi * cutoff * dt))
                    position = state.position + weight * (z - state.position)
                    covariance = state.covariance
                elif self.mode == "kalman":
                    f = np.array([[1., dt], [0., 1.]])
                    process = cfg.process_noise * np.array([[dt**3 / 3, dt**2 / 2], [dt**2 / 2, dt]])
                    covariance = f @ state.covariance @ f.T + process
                    noise = cfg.measurement_noise / quality**2
                    gain = covariance[:, 0] / (covariance[0, 0] + noise)
                    prediction = f @ np.stack((state.position, state.velocity))
                    position, velocity = prediction + gain[:, None] * (z - prediction[0])
                    residual = np.eye(2) - np.outer(gain, [1., 0.])
                    covariance = residual @ covariance @ residual.T + noise * np.outer(gain, gain)
                else:
                    # Confident new observations dominate the bounded motion prior.
                    predict = state.position + np.clip(state.velocity * dt, -.045, .045)
                    weight = quality * (1 - exp(-dt / .055)) + (1 - quality) * .20
                    position = predict + weight * (z - predict)
                    velocity = (1 - weight) * state.velocity + weight * derivative
                    covariance = state.covariance
                state = _State(time, position, velocity, z, covariance)
            self.states[point.index] = state
            if 0 <= state.position[0] <= 1 and 0 <= state.position[1] <= 1:
                output.append(replace(point, x=float(state.position[0]), y=float(state.position[1]),
                                      z=float(state.position[2])))
        return replace(pose, landmarks=tuple(output))


def offline_landmarks(times, poses, *, interpolate=False, savgol=False, config=LandmarkConfig()):
    """Bounded interpolation and quadratic Savitzky–Golay on actual timestamps."""
    if len(times) != len(poses) or any(b <= a for a, b in zip(times, times[1:])) or (len(times) and times[0] < 0):
        raise ValueError("Expected aligned, increasing timestamps.")
    rows = [{p.index: p for p in pose.landmarks if valid(p, config.confidence)} for pose in poses]
    for index in sorted({i for row in rows for i in row}):
        seen = [j for j, row in enumerate(rows) if index in row]
        if interpolate:
            for a, b in zip(seen, seen[1:]):
                if b - a < 2 or times[b] - times[a] > config.max_gap_ms:
                    continue
                p, q = rows[a][index], rows[b][index]
                for j in range(a + 1, b):
                    ratio = (times[j] - times[a]) / (times[b] - times[a])
                    coords = [(1 - ratio) * u + ratio * v for u, v in zip((p.x, p.y, p.z), (q.x, q.y, q.z))]
                    quality = min(point_confidence(p), point_confidence(q)) * .85
                    rows[j][index] = Landmark(index, *coords, quality)
        if savgol:
            visible = [j for j, row in enumerate(rows) if index in row]
            original = {j: rows[j][index] for j in visible}
            for offset in range(2, len(visible) - 2):
                indices = visible[offset - 2:offset + 3]
                j = indices[2]
                if not all(b == a + 1 for a, b in zip(indices, indices[1:])):
                    continue
                if times[indices[-1]] - times[indices[0]] > 2 * config.max_gap_ms:
                    continue
                # Read the original samples; never feed the centered filter its own output.
                points = [original[k] for k in indices]
                t = (np.asarray([times[k] for k in indices]) - times[j]) / 1000
                design = np.column_stack((np.ones(len(t)), t, t**2))
                position = np.linalg.lstsq(design, [(p.x, p.y, p.z) for p in points], rcond=None)[0][0]
                if 0 <= position[0] <= 1 and 0 <= position[1] <= 1:
                    rows[j][index] = replace(original[j], x=float(position[0]), y=float(position[1]), z=float(position[2]))
    return [replace(pose, landmarks=tuple(rows[j][i] for i in sorted(rows[j]))) for j, pose in enumerate(poses)]


@dataclass(frozen=True, slots=True)
class Region:
    x1: int
    y1: int
    x2: int
    y2: int

    def remap(self, pose: PoseResult, width: int, height: int) -> PoseResult:
        w, h = self.x2 - self.x1, self.y2 - self.y1
        return replace(pose, landmarks=tuple(replace(p, x=(p.x*w + self.x1)/width, y=(p.y*h + self.y1)/height,
                                                     z=p.z*w/width) for p in pose.landmarks))


def person_region(pose: PoseResult, width: int, height: int, expansion: float = .32) -> Region | None:
    points = {p.index: p for p in pose.landmarks if p.index in BODY and valid(p, .50)}
    if len(points) < 8 or len(TORSO & points.keys()) < 3:
        return None
    xy = np.array([(p.x * width, p.y * height) for p in points.values()])
    low, high = xy.min(axis=0), xy.max(axis=0)
    pad = max(24, expansion * max(high - low))
    x1, y1 = np.maximum(0, np.floor(low - pad)).astype(int)
    x2, y2 = np.minimum((width, height), np.ceil(high + pad)).astype(int)
    if (x2 - x1) * (y2 - y1) >= .97 * width * height or min(x2 - x1, y2 - y1) < 48:
        return None
    return Region(x1, y1, x2, y2)


class AdaptiveCrop:
    """Use a stateless image estimator with periodic full-frame re-detection."""
    def __init__(self, estimate, *, refresh: int = 8, expansion: float = .32):
        if refresh < 1 or not 0 <= expansion <= 1:
            raise ValueError("Invalid ROI configuration.")
        self.estimate_image, self.refresh, self.expansion = estimate, refresh, expansion
        self.region = None
        self.crops = self.fallbacks = 0
        self._shape = None

    def estimate(self, frame: VideoFrame) -> PoseResult:
        h, w = frame.bgr.shape[:2]
        start = perf_counter_ns()
        pose = None
        if self.region is not None and self._shape == (h, w) and frame.index % self.refresh:
            r = self.region
            cropped = replace(frame, bgr=frame.bgr[r.y1:r.y2, r.x1:r.x2].copy())
            raw = self.estimate_image(cropped)
            self.crops += 1
            if sum(p.index in TORSO and valid(p, .55) for p in raw.landmarks) >= 3:
                pose = r.remap(raw, w, h)
            else:
                self.fallbacks += 1
        if pose is None:
            pose = self.estimate_image(frame)
        self._shape = h, w
        self.region = person_region(pose, w, h, self.expansion)
        return replace(pose, inference_ns=perf_counter_ns() - start)

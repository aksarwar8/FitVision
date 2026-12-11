"""Experimental viewpoint estimates from projected and estimated 3D geometry."""

from math import atan2, degrees

import numpy as np

from fitvision.movement_geometry import point_confidence

VIEWS = ("front", "side", "oblique", "unknown")


def evidence(pose, width, height, *, world=False):
    landmarks = pose.world_landmarks if world else pose.landmarks
    by_index = {p.index: p for p in landmarks if point_confidence(p) >= .53
                and np.isfinite((p.x, p.y, p.z)).all() and (world or (0 <= p.x <= 1 and 0 <= p.y <= 1))}
    estimates = []
    for a, b in ((11, 12), (23, 24)):
        if a not in by_index or b not in by_index:
            continue
        left, right = by_index[a], by_index[b]
        if world:
            x, z = abs(right.x-left.x), abs(right.z-left.z)
            if np.hypot(x, z) < .06:
                continue
            value = degrees(atan2(z, x))
        else:
            opposite_a, opposite_b = (23,24) if a == 11 else (11,12)
            lengths = [np.hypot((p.x-by_index[q].x)*width, (p.y-by_index[q].y)*height)
                       for p, q in ((left, opposite_a), (right, opposite_b)) if q in by_index]
            if not lengths or min(lengths) < 8:
                continue
            span = np.hypot((right.x-left.x)*width, (right.y-left.y)*height)
            value = degrees(np.arccos(np.clip(span / (1.04 * np.mean(lengths)), 0, 1)))
        estimates.append((value, min(point_confidence(left), point_confidence(right))))
    if not estimates:
        return None, 0.
    if len(estimates) == 2 and abs(estimates[0][0]-estimates[1][0]) > 50:
        return None, 0.
    yaw = float(np.average([a for a, _ in estimates], weights=[b for _, b in estimates]))
    quality = min(b for _, b in estimates) * (1. if len(estimates) == 2 else .80)
    return yaw, float(quality)


def classify(yaw, quality):
    if yaw is None:
        return "unknown", 0.
    label = "front" if yaw < 29 else "side" if yaw > 64 else "oblique"
    factor = .62 + .38 * min(1., min(abs(yaw-29), abs(yaw-64))/18)
    return label, quality * factor


class ViewSmoother:
    def __init__(self):
        self._value = self._time = None

    def update(self, time, yaw, quality):
        if self._time is not None and time <= self._time:
            raise ValueError("View timestamps must increase.")
        dt = None if self._time is None else time-self._time
        self._time = time
        if yaw is None:
            self._value = None
            return "unknown", 0.
        gain = 1. if self._value is None or dt is None or dt > 300 else 1 - np.exp(-dt*quality/230)
        prior = yaw if self._value is None else self._value
        self._value = prior + gain * (yaw-prior)
        return classify(self._value, quality)

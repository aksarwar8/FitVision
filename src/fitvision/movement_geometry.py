"""Confidence-gated projected and estimated world-space movement geometry."""

from dataclasses import dataclass
from math import atan2, degrees, isfinite

import numpy as np

from .features import JOINT_TRIPLETS
from .geometry import joint_angles_degrees
from .pose import Landmark, PoseResult

TORSO = (11, 12, 23, 24)


@dataclass(frozen=True, slots=True)
class Measurement:
    value: float
    confidence: float


@dataclass(frozen=True, slots=True)
class Viewpoint:
    label: str
    confidence: float
    width_to_torso: float | None
    reliable: tuple[str, ...] = ()


def point_confidence(point: Landmark) -> float:
    visibility = point.visibility
    presence = point.presence if point.presence is not None else 1.
    if visibility is None or not (0 <= visibility <= 1 and 0 <= presence <= 1):
        return 0.
    return min(visibility, presence)


def visible_points(landmarks, width: int, height: int, minimum: float) -> dict:
    return {p.index: (np.array([p.x * width, p.y * height]), point_confidence(p))
            for p in landmarks if point_confidence(p) >= minimum
            and 0 <= p.x <= 1 and 0 <= p.y <= 1}


def midpoint(points, a, b):
    return (points[a][0] + points[b][0]) / 2


def viewpoint(points: dict, *, side_max: float = .40, front_min: float = .78) -> Viewpoint:
    if any(i not in points for i in TORSO):
        return Viewpoint("unknown", 0., None)
    shoulders = midpoint(points, 11, 12)
    hips = midpoint(points, 23, 24)
    length = np.linalg.norm(shoulders - hips)
    if not isfinite(length) or length < 8:
        return Viewpoint("unknown", 0., None)
    # Use image-plane breadth orthogonal to the projected torso axis.
    up = (shoulders - hips) / length
    lateral = np.array([-up[1], up[0]])
    shoulder_width = abs(float((points[11][0] - points[12][0]) @ lateral)) / length
    hip_width = abs(float((points[23][0] - points[24][0]) @ lateral)) / length
    if abs(shoulder_width - hip_width) > .55:
        return Viewpoint("unknown", 0., None)
    ratio = (shoulder_width + hip_width) / 2
    margin = min(abs(ratio - side_max), abs(ratio - front_min))
    quality = min(points[i][1] for i in TORSO)
    if margin < .035:
        return Viewpoint("unknown", 0., ratio)
    label = "side" if ratio < side_max else "front" if ratio > front_min else "oblique"
    if label == "front" and (0 not in points or not ({2, 5} & points.keys())):
        return Viewpoint("unknown", 0., ratio)
    reliability = {
        "side": ("sagittal_angle", "torso_inclination", "elbow_drift"),
        "front": ("bilateral_angle", "lateral_sway"),
        "oblique": ("projected_angle",),
    }
    return Viewpoint(label, quality * min(1., .55 + margin / .32), ratio, reliability[label])


def projected_measurements(points: dict, view: Viewpoint) -> dict[str, Measurement]:
    if any(i not in points for i in TORSO):
        return {}
    shoulders, hips = midpoint(points, 11, 12), midpoint(points, 23, 24)
    torso = shoulders - hips
    length = np.linalg.norm(torso)
    if length < 8:
        return {}
    confidence = min(view.confidence, *(points[i][1] for i in TORSO))
    measured = {}
    if "torso_inclination" in view.reliable:
        angle = degrees(atan2(abs(torso[0]), -torso[1]))
        measured["torso_inclination_deg"] = Measurement(angle, confidence)
    if "lateral_sway" in view.reliable:
        measured["lateral_torso_offset"] = Measurement(float(torso[0] / length), confidence)
    if "elbow_drift" in view.reliable or "lateral_sway" in view.reliable:
        for side, shoulder, elbow in (("left", 11, 13), ("right", 12, 14)):
            if elbow in points:
                offset = (points[elbow][0][0] - points[shoulder][0][0]) / length
                measured[f"{side}_elbow_offset"] = Measurement(float(offset), min(confidence, points[elbow][1]))
    return measured


@dataclass(frozen=True, slots=True)
class BodyFrame:
    points: dict[int, tuple[float, float, float]]
    angles_deg: dict[str, float]


def world_body_frame(pose: PoseResult, minimum: float = .60) -> BodyFrame | None:
    """Estimated 3D in a hip-centered, torso-length coordinate system."""
    image_points = {p.index for p in pose.landmarks if point_confidence(p) >= minimum
                    and 0 <= p.x <= 1 and 0 <= p.y <= 1}
    points = {p.index: np.array([p.x, p.y, p.z]) for p in pose.world_landmarks
              if p.index in image_points and point_confidence(p) >= minimum
              and all(isfinite(v) for v in (p.x, p.y, p.z))}
    if any(i not in points for i in TORSO):
        return None
    origin = (points[23] + points[24]) / 2
    up = (points[11] + points[12]) / 2 - origin
    length = np.linalg.norm(up)
    if length < 1e-6:
        return None
    up /= length
    across = points[12] - points[11]
    across -= across @ up * up
    span = np.linalg.norm(across)
    if span / length < .15:
        return None
    across /= span
    basis = np.stack((across, up, np.cross(across, up)))
    relative = {i: tuple(float(v) for v in (basis @ (point - origin)) / length) for i, point in points.items()}
    angles = {}
    for name, indices in JOINT_TRIPLETS.items():
        if all(i in relative for i in indices):
            angle = float(joint_angles_degrees(np.asarray([relative[i] for i in indices])))
            if isfinite(angle):
                angles[name] = angle
    return BodyFrame(relative, angles)

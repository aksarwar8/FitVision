"""Associate pose wrists and equipment observations using body-scale geometry."""

from dataclasses import dataclass
from math import hypot, isfinite
from statistics import median
from typing import Literal

from .pose import PoseResult
from .tracking import Track, box_center

XY = tuple[float, float]
HandState = Literal["held", "released", "unknown"]
HANDS = {"left": 15, "right": 16}


@dataclass(frozen=True, slots=True)
class AssociationConfig:
    min_landmark: float = .55
    min_track: float = .15
    max_distance: float = .34
    max_relative_speed: float = 3.
    hold_ms: int = 160
    release_ms: int = 170
    occlusion_ms: int = 350
    switch_margin: float = .16
    cropped_scale: bool = False

    def __post_init__(self) -> None:
        if (not 0 <= self.min_landmark <= 1 or not 0 <= self.min_track <= 1
                or not isfinite(self.max_distance) or self.max_distance <= 0
                or not isfinite(self.max_relative_speed) or self.max_relative_speed <= 0
                or not 0 <= self.switch_margin < 1 or min(self.hold_ms, self.release_ms, self.occlusion_ms) <= 0):
            raise ValueError("Invalid wrist association configuration.")


@dataclass(frozen=True, slots=True)
class HandAssociation:
    side: str
    state: HandState
    track_id: int | None
    class_id: int | None
    confidence: float
    observed: bool
    wrist_distance: float | None = None
    center_px: XY | None = None
    relative_wrist: XY | None = None
    relative_shoulder: XY | None = None
    relative_hip: XY | None = None
    torso_px: float | None = None
    scale_source: str | None = None
    association_scale_px: float | None = None


@dataclass(slots=True)
class _Hand:
    current: int | None = None
    candidate: int | None = None
    candidate_ms: int = 0
    last_visible_ms: int | None = None
    away_ms: int | None = None
    released: bool = False


def pose_pixels(pose: PoseResult, width: int, height: int, threshold: float):
    points: dict[int, tuple[XY, float]] = {}
    for landmark in pose.landmarks:
        scores = [landmark.visibility] + ([] if landmark.presence is None else [landmark.presence])
        if (all(score is not None and threshold <= score <= 1 for score in scores)
                and 0 <= landmark.x <= 1 and 0 <= landmark.y <= 1):
            points[landmark.index] = ((landmark.x * width, landmark.y * height), min(scores))
    lengths = [hypot(points[shoulder][0][0] - points[hip][0][0],
                     points[shoulder][0][1] - points[hip][0][1])
               for shoulder, hip in ((11, 23), (12, 24)) if shoulder in points and hip in points]
    valid = [length for length in lengths if length >= 2]
    return points, median(valid) if valid else None


def _relative(center: XY, target: XY | None, scale: float) -> XY | None:
    return None if target is None else ((center[0] - target[0]) / scale, (center[1] - target[1]) / scale)


def cropped_body_scale(points: dict[int, tuple[XY, float]], wrist: int) -> float | None:
    """Use two visible arm segments corroborated by the shoulder span."""
    indices = (11, 12, wrist - 4, wrist - 2, wrist)
    if not all(index in points for index in indices):
        return None
    a, b, shoulder, elbow, hand = (points[index][0] for index in indices)
    span = hypot(a[0] - b[0], a[1] - b[1])
    upper = hypot(shoulder[0] - elbow[0], shoulder[1] - elbow[1])
    lower = hypot(elbow[0] - hand[0], elbow[1] - hand[1])
    if min(upper, lower, span) < 8 or not .55 <= upper / lower <= 2.2:
        return None
    arm = upper + lower
    if not .40 <= span / arm <= 1.25:
        return None
    return min(arm, span * 1.45)


class WristAssociator:
    def __init__(self, config: AssociationConfig = AssociationConfig()) -> None:
        self.config = config
        self._hands = {side: _Hand() for side in HANDS}
        self._last_ms = -1
        self._offsets: dict[tuple[str, int], tuple[int, XY, float]] = {}

    def update(self, timestamp_ms: int, pose: PoseResult, tracks: tuple[Track, ...],
               width: int, height: int) -> tuple[HandAssociation, ...]:
        if timestamp_ms <= self._last_ms or min(width, height) < 1:
            raise ValueError("Invalid association timestamp or image size.")
        self._last_ms = timestamp_ms
        config = self.config
        points, torso = pose_pixels(pose, width, height, config.min_landmark)
        fallback_points = points
        if torso is None and config.cropped_scale:
            fallback_points, _ = pose_pixels(pose, width, height, max(.70, config.min_landmark))
        observed = {track.id: track for track in tracks if track.state == "confirmed"
                    and track.point.observed and track.confidence >= config.min_track}
        active_ids = {track.id for track in tracks}
        self._offsets = {k: v for k, v in self._offsets.items()
                         if k[1] in active_ids and timestamp_ms - v[0] <= config.occlusion_ms}
        results = []
        for side, wrist_index in HANDS.items():
            hand = self._hands[side]
            if hand.last_visible_ms is not None and timestamp_ms - hand.last_visible_ms > config.occlusion_ms:
                self._hands[side] = hand = _Hand()
            scale = torso
            if scale is None and config.cropped_scale:
                scale = cropped_body_scale(fallback_points, wrist_index)
            if scale is None or wrist_index not in points or not observed:
                # Retain the identity internally while observations are missing.
                hand.away_ms = None
                results.append(HandAssociation(side, "unknown", hand.current, None, 0., False))
                continue
            wrist, wrist_confidence = points[wrist_index]
            candidates = {}
            for track in observed.values():
                box = track.point.box
                center = box_center(box)
                # For long bars the hand may sit far along the major axis, so compare
                # to the closest point on the horizontal/vertical midline.
                if track.class_id == 1:
                    if box.xywh[2] >= box.xywh[3]:
                        anchor = (min(max(wrist[0], box.x1), box.x2), center[1])
                    else:
                        anchor = (center[0], min(max(wrist[1], box.y1), box.y2))
                else:
                    anchor = center
                distance = hypot(wrist[0] - anchor[0], wrist[1] - anchor[1]) / scale
                offset = (center[0] - wrist[0], center[1] - wrist[1])
                previous = self._offsets.get((side, track.id))
                self._offsets[side, track.id] = timestamp_ms, offset, scale
                speed = 0.
                if previous is not None:
                    old_time, old_offset, old_scale = previous
                    dt = (timestamp_ms - old_time) / 1000
                    if torso is None:
                        motion = hypot(offset[0] - old_offset[0], offset[1] - old_offset[1])
                        speed = motion / (dt * min(scale, old_scale))
                    else:
                        speed = hypot(offset[0] / scale - old_offset[0] / old_scale,
                                      offset[1] / scale - old_offset[1] / old_scale) / dt
                limit = config.max_distance if torso is not None else min(config.max_distance, .28)
                if distance <= limit and speed <= config.max_relative_speed:
                    confidence = min(wrist_confidence, track.confidence) * (1 - .5 * distance / limit)
                    if torso is None:
                        confidence *= .85
                    candidates[track.id] = distance, confidence
            if hand.current in observed or candidates:
                hand.last_visible_ms = timestamp_ms
            best = max(candidates, key=lambda i: (candidates[i][1], -i), default=None)
            current = hand.current
            if current in candidates and (best is None or best == current
                    or candidates[best][1] < candidates[current][1] + config.switch_margin):
                best = current
            if best != hand.candidate:
                hand.candidate, hand.candidate_ms = best, timestamp_ms
            if best is not None and timestamp_ms - hand.candidate_ms >= config.hold_ms:
                hand.current = best
                hand.released = False
            if hand.current in candidates:
                hand.away_ms = None
                track = observed[hand.current]
                center = box_center(track.point.box)
                shoulder = points.get(11 if side == "left" else 12, (None, 0))[0]
                hip = points.get(23 if side == "left" else 24, (None, 0))[0]
                distance, confidence = candidates[track.id]
                results.append(HandAssociation(
                    side, "held", track.id, track.class_id, confidence, True, distance, center,
                    _relative(center, wrist, scale), _relative(center, shoulder, scale),
                    _relative(center, hip, torso) if torso is not None else None, torso,
                    "torso" if torso is not None else "shoulder-and-arm", scale,
                ))
                continue
            if current in observed and best is None:
                if hand.away_ms is None:
                    hand.away_ms = timestamp_ms
                if timestamp_ms - hand.away_ms >= config.release_ms:
                    hand.current = None
                    hand.released = True
            else:
                hand.away_ms = None
            results.append(HandAssociation(side, "released" if hand.released else "unknown",
                                           hand.current, None, 0., False))
        return tuple(results)

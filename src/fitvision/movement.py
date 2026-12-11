"""Image-plane movement and tempo measurements for completed pose repetitions."""

from collections import Counter
from dataclasses import dataclass
from math import hypot
from statistics import mean, median, pstdev

from .association import HandAssociation
from .repetitions import RepEvent


@dataclass(frozen=True, slots=True)
class MovementFrame:
    timestamp_ms: int
    hands: tuple[HandAssociation, ...]


@dataclass(frozen=True, slots=True)
class HandMovement:
    side: str
    track_id: int | None
    observed_samples: int
    coverage: float
    confidence: float | None = None
    net_displacement_px: float | None = None
    excursion_px: float | None = None
    amplitude_torso: float | None = None
    mean_speed_px_s: float | None = None
    peak_speed_px_s: float | None = None
    speed_variation: float | None = None
    timing_distance_ms: int | None = None


@dataclass(frozen=True, slots=True)
class RepMovement:
    exercise: str
    repetition: int
    start_ms: int
    end_ms: int
    concentric_ms: int
    eccentric_ms: int
    total_ms: int
    left: HandMovement
    right: HandMovement
    amplitude_symmetry: float | None
    equipment_evidence: str


def _distance(a, b):
    return hypot(a[0] - b[0], a[1] - b[1])


def _hand_movement(side: str, frames: list[MovementFrame], rep: RepEvent,
                   max_gap_ms: int) -> HandMovement:
    candidates = [(frame.timestamp_ms, hand) for frame in frames for hand in frame.hands
                  if hand.side == side and hand.state == "held" and hand.observed
                  and hand.track_id is not None and hand.center_px is not None]
    if not candidates:
        return HandMovement(side, None, 0, 0.)
    frequencies = Counter(hand.track_id for _, hand in candidates)
    track_id = frequencies.most_common(1)[0][0]
    observations = [(time, hand) for time, hand in candidates if hand.track_id == track_id]
    coverage = len(observations) / len(frames)
    confidence = mean(hand.confidence for _, hand in observations)
    if len(observations) < 2:
        return HandMovement(side, track_id, len(observations), coverage, confidence)

    # Separate contiguous observations. A gap does not establish a motion path.
    runs = [[]]
    for time, hand in observations:
        if runs[-1] and time - runs[-1][-1][0] > max_gap_ms:
            runs.append([])
        runs[-1].append((time, hand))
    longest = max(runs, key=len)
    if len(longest) < 2:
        return HandMovement(side, track_id, len(observations), coverage, confidence)
    start_time, first = longest[0]
    end_time, last = longest[-1]
    excursion, peak_time = max((_distance(hand.center_px, first.center_px), time)
                               for time, hand in longest)
    relative = [hand.relative_hip for _, hand in longest if hand.relative_hip is not None]
    amplitude = max((_distance(value, relative[0]) for value in relative), default=None)
    steps, speeds = [], []
    for run in runs:
        for (a, left), (b, right) in zip(run, run[1:]):
            move = _distance(left.center_px, right.center_px)
            dt = (b - a) / 1000
            steps.append((move, dt))
            speeds.append(move / dt)
    average = sum(step[0] for step in steps) / sum(step[1] for step in steps)
    variation = pstdev(speeds) / mean(speeds) if len(speeds) >= 3 and mean(speeds) > 0 else None
    turnover_distance = abs(rep.turnover_ms - peak_time) if start_time <= rep.turnover_ms <= end_time else None
    return HandMovement(side, track_id, len(observations), coverage, confidence,
                        _distance(first.center_px, last.center_px), excursion, amplitude,
                        average, max(speeds), variation, turnover_distance)


def repetition_movement(rep: RepEvent, frames: list[MovementFrame], *,
                        max_gap_ms: int = 350) -> RepMovement:
    if max_gap_ms < 1:
        raise ValueError("Movement max_gap_ms must be positive.")
    segment = [frame for frame in frames if rep.start_ms <= frame.timestamp_ms <= rep.end_ms]
    if any(a.timestamp_ms >= b.timestamp_ms for a, b in zip(segment, segment[1:])):
        raise ValueError("Movement frames must be in timestamp order.")
    left, right = (_hand_movement(side, segment, rep, max_gap_ms) for side in ("left", "right"))
    a, b = left.amplitude_torso, right.amplitude_torso
    symmetry = min(a, b) / max(a, b) if (a is not None and b is not None and max(a, b) > 0
                                        and left.track_id != right.track_id) else None
    usable = [hand for hand in (left, right) if hand.coverage >= .4 and hand.confidence >= .25
              and hand.amplitude_torso is not None and hand.timing_distance_ms is not None]
    if not usable:
        evidence = "insufficient"
    elif any(hand.amplitude_torso >= .10 and hand.timing_distance_ms <= max(350, rep.duration_ms * .25)
             for hand in usable):
        evidence = "supported"
    else:
        evidence = "discordant"
    concentric, eccentric = ((rep.return_ms, rep.contraction_ms) if rep.exercise == "squat"
                             else (rep.contraction_ms, rep.return_ms))
    return RepMovement(rep.exercise, rep.repetition, rep.start_ms, rep.end_ms,
                       concentric, eccentric, rep.duration_ms, left, right, symmetry, evidence)


def movement_consistency(repetitions: list[RepMovement]) -> dict:
    """Report within-exercise variation; unobserved modality stays null."""
    result = {}
    for exercise in sorted({rep.exercise for rep in repetitions}):
        rows = [rep for rep in repetitions if rep.exercise == exercise]
        duration = [rep.total_ms for rep in rows]
        amplitudes = [median(observed) for rep in rows if (
            observed := [hand.amplitude_torso for hand in (rep.left, rep.right)
                         if hand.amplitude_torso is not None and hand.coverage >= .4]
        )]
        result[exercise] = {
            "repetitions": len(rows),
            "equipment_amplitude_samples": len(amplitudes),
            "duration_cv": pstdev(duration) / mean(duration) if len(duration) > 1 and mean(duration) else None,
            "equipment_amplitude_cv": (
                pstdev(amplitudes) / mean(amplitudes) if len(amplitudes) > 1 and mean(amplitudes) else None
            ),
        }
    return result

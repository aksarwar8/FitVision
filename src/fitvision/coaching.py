"""Viewpoint-aware observations, repetition quality and causal feedback."""

from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import asdict, dataclass, fields, replace
from math import isfinite
from statistics import median, pstdev

import numpy as np

from .exercises import PROFILES
from .features import JOINT_TRIPLETS, FrameFeatures
from .movement_geometry import (Measurement, Viewpoint, projected_measurements,
                                visible_points, viewpoint, world_body_frame)
from .movement_phases import PhaseConfig, PhaseObservation, PhaseRecognizer
from .pose import PoseResult
from .repetitions import RepEvent
from .workout_segments import Timeline


@dataclass(frozen=True, slots=True)
class FormProfile:
    joint: str
    target_rom_deg: float
    asymmetry_limit_deg: float
    torso_limit_deg: float
    elbow_travel_limit: float | None
    lateral_sway_limit: float

    def __post_init__(self):
        limits = [getattr(self, field.name) for field in fields(self)
                  if field.name != "joint" and getattr(self, field.name) is not None]
        if self.joint not in ("knee", "hip", "elbow", "shoulder") or not all(
                isfinite(value) and value > 0 for value in limits):
            raise ValueError("Form profile requires a supported joint and positive finite thresholds.")


FORM_PROFILES = {
    "squat": FormProfile("hip", 60., 18., 48., None, .16),
    "bicep-curl": FormProfile("elbow", 65., 20., 22., .24, .14),
    "shoulder-press": FormProfile("elbow", 45., 20., 26., .36, .16),
}


@dataclass(frozen=True, slots=True)
class CoachingConfig:
    min_confidence: float = .60
    min_rep_coverage: float = .65
    persistence_ms: int = 170
    cooldown_ms: int = 3500
    feedback_min_confidence: float = .73
    trajectory_3d: bool = False

    def __post_init__(self):
        if (not 0 < self.min_confidence <= self.feedback_min_confidence <= 1
                or not 0 < self.min_rep_coverage <= 1
                or min(self.persistence_ms, self.cooldown_ms) < 0):
            raise ValueError("Invalid coaching quality or feedback thresholds.")


@dataclass(frozen=True, slots=True)
class Finding:
    code: str
    exercise: str
    start_ms: int
    end_ms: int
    confidence: float
    severity: str
    viewpoint: str
    measurements: dict[str, float]
    explanation: str


class FeedbackEngine:
    def __init__(self, config: CoachingConfig, notify: Callable[[Finding], None] | None = None):
        self.config, self.notify = config, notify
        self.history: list[Finding] = []
        self._last_by_code: dict[str, int] = {}

    def accept(self, finding: Finding, *, phase: str) -> bool:
        if (phase not in ("eccentric", "concentric", "pause", "transition")
                or not self.config.feedback_min_confidence <= finding.confidence <= 1
                or not 0 <= finding.start_ms <= finding.end_ms):
            return False
        last = self.history[-1].end_ms if self.history else -float("inf")
        previous = self._last_by_code.get(finding.code, -float("inf"))
        cooldown = self.config.cooldown_ms
        if finding.end_ms - last < cooldown or finding.end_ms - previous < 2 * cooldown:
            return False
        self.history.append(finding)
        self._last_by_code[finding.code] = finding.end_ms
        if self.notify is not None:
            self.notify(finding)
        return True


@dataclass(frozen=True, slots=True)
class MovementSample:
    exercise: str
    phase: PhaseObservation
    view: Viewpoint
    asymmetry: Measurement | None
    geometry: dict[str, Measurement]


def _component(value, reference):
    return round(100 * min(1., max(0., value / reference)), 2)


def _spread(values):
    return float(np.ptp(np.percentile(values, [5, 95]))) if len(values) >= 4 else None


class MovementCoach:
    """Runs downstream of the existing counter and leaves its decisions untouched."""

    def __init__(self, config: CoachingConfig = CoachingConfig(), *, profiles=None,
                 phase_config: PhaseConfig | None = None, notify=None):
        self.config = config
        self.profiles = dict(FORM_PROFILES if profiles is None else profiles)
        if set(self.profiles) != set(PROFILES):
            raise ValueError("Supply exactly one form profile for each supported exercise.")
        self.phase_config = phase_config or PhaseConfig(min_confidence=config.min_confidence)
        self.feedback = FeedbackEngine(config, notify)
        self.samples: list[MovementSample] = []
        self.findings: list[Finding] = []
        self.world: list[dict] = []
        self.view_timeline = Timeline()
        self.phase_timeline = Timeline()
        self._phase, self._exercise = None, None
        self._pending: dict[str, tuple[int, int, float, str]] = {}
        self._emitted: set[str] = set()
        self._side = None

    def observe(self, exercise: str, features: FrameFeatures, pose: PoseResult, width: int, height: int) -> MovementSample:
        time = features.timestamp_ms
        points = visible_points(pose.landmarks, width, height, self.config.min_confidence)
        view = viewpoint(points)
        self.view_timeline.update(time, view.label, view.confidence)
        if exercise != self._exercise:
            self._exercise, self._side = exercise, None
            self._pending.clear()
            self._emitted.clear()
            profile = PROFILES.get(exercise)
            rest = (profile.flexion_deg if profile.starts_at == "flexed" else profile.extension_deg) if profile else None
            self._phase = PhaseRecognizer(exercise, rest, self.phase_config) if profile else None
        form = self.profiles.get(exercise)
        geometry = projected_measurements(points, view)
        phase = PhaseObservation(time, "unknown", 0.)
        asymmetry = None
        if form is not None:
            readings = {}
            for side in ("left", "right"):
                joint = f"{side}_{form.joint}"
                indices = JOINT_TRIPLETS[joint]
                measurement = features.joints.get(joint)
                if measurement is not None and all(i in points for i in indices):
                    readings[side] = measurement, min(points[i][1] for i in indices)
            if self._side not in readings:
                self._side = max(readings, key=lambda side: readings[side][1], default=None)
            if self._side is not None:
                axis, confidence = readings[self._side]
                phase = self._phase.update(time, axis.smoothed_deg, axis.velocity_deg_s, confidence, self._side)
            else:
                phase = self._phase.update(time, None, None, 0.)
            if "bilateral_angle" in view.reliable and len(readings) == 2:
                value = features.asymmetry_deg.get(form.joint)
                if value is not None:
                    asymmetry = Measurement(value, min(view.confidence, *(x[1] for x in readings.values())))
            if phase.label in ("eccentric", "concentric", "pause"):
                self._observe_rules(time, exercise, phase, view, geometry, asymmetry, form)
            else:
                self._pending.clear()
                self._emitted.clear()
        self.phase_timeline.update(time, phase.label, phase.confidence)
        sample = MovementSample(exercise, phase, view, asymmetry, geometry)
        self.samples.append(sample)
        if self.config.trajectory_3d:
            self._record_world(time, pose, features)
        return sample

    def _observe_rules(self, time, exercise, phase, view, geometry, asymmetry, form):
        rules = [
            ("projected_torso_inclination", geometry.get("torso_inclination_deg"), form.torso_limit_deg,
             "Torso inclination exceeded the configured projected-angle threshold."),
            ("bilateral_angle_difference", asymmetry, form.asymmetry_limit_deg,
             "The projected left and right joint angles differed throughout this interval."),
        ]
        for code, measure, limit, explanation in rules:
            if measure is None or measure.value <= limit or measure.confidence < self.config.min_confidence:
                self._pending.pop(code, None)
                self._emitted.discard(code)
                continue
            start, last, confidence, previous_view = self._pending.get(
                code, (time, time, measure.confidence, view.label))
            if time - last > self.phase_config.max_gap_ms or previous_view != view.label:
                start, confidence = time, measure.confidence
                self._emitted.discard(code)
            confidence = min(confidence, measure.confidence, phase.confidence)
            self._pending[code] = start, time, confidence, view.label
            if time - start >= self.config.persistence_ms and code not in self._emitted:
                finding = Finding(code, exercise, start, time, confidence,
                                  "review" if measure.value >= 1.4 * limit else "observation", view.label,
                                  {"value": measure.value, "threshold": limit}, explanation)
                self.findings.append(finding)
                self._emitted.add(code)
                self.feedback.accept(finding, phase=phase.label)

    def _record_world(self, time, pose, features):
        body = world_body_frame(pose, self.config.min_confidence)
        if body is None:
            return
        previous = self.world[-1] if self.world else None
        points = {str(i): body.points[i] for i in (15, 16, 25, 26, 27, 28) if i in body.points}
        displacement = {}
        if previous is not None and time - previous["timestamp_ms"] <= self.phase_config.max_gap_ms:
            displacement = {i: float(np.linalg.norm(np.subtract(p, previous["points"][i])))
                            for i, p in points.items() if i in previous["points"]}
        self.world.append({"timestamp_ms": time, "points": points, "step_displacement_torso": displacement,
                           "angles_deg": body.angles_deg, "projected_angles_deg": {
                               k: row.raw_deg for k, row in features.joints.items()
                               if k in body.angles_deg and row.raw_deg is not None}})

    def _rep(self, rep: RepEvent, previous: list[dict], rows: list[MovementSample]) -> dict:
        form = self.profiles[rep.exercise]
        phases = defaultdict(int)
        covered = 0
        speeds = []
        symmetry = []
        angles = []
        geometries = defaultdict(list)
        for first, second in zip(rows, rows[1:]):
            delta = second.phase.timestamp_ms - first.phase.timestamp_ms
            if not 0 < delta <= self.phase_config.max_gap_ms:
                continue
            if first.phase.label != "unknown" and second.phase.label != "unknown":
                phases[first.phase.label] += delta
            if (first.phase.side == second.phase.side == rep.measurement_side
                    and first.phase.velocity_deg_s is not None and second.phase.velocity_deg_s is not None):
                covered += delta
                angles.append(first.phase.angle_deg)
                if first.phase.label in ("eccentric", "concentric"):
                    speeds.append((abs(first.phase.velocity_deg_s), delta))
            if first.asymmetry is not None and first.asymmetry.confidence >= self.config.min_confidence:
                symmetry.append((first.asymmetry.value, delta))
            for key, measure in first.geometry.items():
                if measure.confidence >= self.config.min_confidence:
                    geometries[(first.view.label, key)].append((measure.value, delta, measure.confidence))
        duration = rep.duration_ms
        coverage = min(1., covered / max(1, duration))
        views = Counter(row.view.label for row in rows)
        form_view = views.most_common(1)[0][0] if views else "unknown"
        def average(items):
            return sum(value * weight for value, weight in items) / sum(weight for _, weight in items) if items else None

        range_deg = _spread(angles)
        bilateral_coverage = sum(weight for _, weight in symmetry) / max(1, duration)
        asymmetry_deg = average(symmetry) if bilateral_coverage >= self.config.min_rep_coverage else None
        rep_findings = []
        for key, limit, code, explanation in (
            ("torso_inclination_deg", form.torso_limit_deg, "rep_torso_inclination",
             "Median projected torso inclination exceeded the configured threshold."),
            (f"{rep.measurement_side}_elbow_offset", form.elbow_travel_limit, "elbow_displacement",
             "Projected elbow travel relative to the shoulder exceeded the configured torso-normalized threshold."),
            ("lateral_torso_offset", form.lateral_sway_limit, "lateral_torso_sway",
             "Projected lateral torso displacement varied across this repetition."),
        ):
            values = geometries[(form_view, key)]
            if limit is None or len(values) < 4 or sum(x[1] for x in values) / max(1, duration) < self.config.min_rep_coverage:
                continue
            aggregate = median(x[0] for x in values) if key == "torso_inclination_deg" else _spread([x[0] for x in values])
            if aggregate is not None and aggregate > limit:
                rep_findings.append(Finding(code, rep.exercise, rep.start_ms, rep.end_ms, min(x[2] for x in values),
                                            "observation", form_view, {"value": aggregate, "threshold": limit}, explanation))
        current_findings = rep_findings + [f for f in self.findings if f.exercise == rep.exercise
                                          and rep.start_ms <= f.end_ms <= rep.end_ms]
        comparable = [x["duration_ms"] for x in previous[-5:] if x["status"] == "measured"
                      and x["viewpoint"] == form_view and x["measurement_side"] == rep.measurement_side]
        timing_coverage = sum(phases.values()) / max(1, duration)
        reliable_view = {"squat": ("side",), "bicep-curl": ("side",),
                         "shoulder-press": ("front", "side")}[rep.exercise]
        reliable_rom = (form_view in reliable_view and range_deg is not None
                        and views[form_view] >= self.config.min_rep_coverage * len(rows))
        rules_observed = any(sum(x[1] for x in values) / max(1, duration) >= self.config.min_rep_coverage
                             for (view, _), values in geometries.items() if view == form_view)
        components = {
            "range_of_motion": _component(range_deg, form.target_rom_deg) if reliable_rom else None,
            "temporal_consistency": _component(1 - abs(duration - median(comparable)) / max(1, median(comparable)), 1)
            if len(comparable) >= 2 and timing_coverage >= self.config.min_rep_coverage else None,
            "bilateral_symmetry": _component(1 - asymmetry_deg / (2 * form.asymmetry_limit_deg), 1)
            if asymmetry_deg is not None else None,
            "form_observations": float(max(0, 100 - 20 * len({finding.code for finding in current_findings})))
            if rules_observed else None,
            "measurement_coverage": _component(coverage, 1),
        }
        status = "measured" if coverage >= self.config.min_rep_coverage and reliable_rom else "insufficient-evidence"
        available = [value for value in components.values() if value is not None]
        return {
            "exercise": rep.exercise, "repetition": rep.repetition, "start_ms": rep.start_ms, "end_ms": rep.end_ms,
            "duration_ms": duration, "measurement_side": rep.measurement_side,
            "status": status, "score": round(sum(available) / len(available), 2) if status == "measured" else None,
            "score_components": components, "range_deg": range_deg, "mean_speed_deg_s": average(speeds),
            "movement_tempo_ms": {k: phases[k] for k in ("concentric", "eccentric", "pause")}
            if timing_coverage >= self.config.min_rep_coverage else None,
            "asymmetry_deg": asymmetry_deg, "measurement_coverage": coverage,
            "timing_coverage": min(1., timing_coverage), "bilateral_coverage": min(1., bilateral_coverage),
            "viewpoint": form_view, "findings": [asdict(finding) for finding in current_findings],
        }

    def report(self, repetitions: list[RepEvent]) -> dict:
        from bisect import bisect_left, bisect_right

        by_exercise = defaultdict(list)
        times = [sample.phase.timestamp_ms for sample in self.samples]
        by_rep = []
        for rep in repetitions:
            rows = [sample for sample in self.samples[bisect_left(times, rep.start_ms):bisect_right(times, rep.end_ms)]
                    if sample.exercise == rep.exercise]
            result = self._rep(rep, by_exercise[rep.exercise], rows)
            by_exercise[rep.exercise].append(result)
            by_rep.append(result)
        end = times[-1] if times else 0
        return {"version": 1, "status": "experimental_projected_movement_indicators",
                "profiles": {name: asdict(profile) for name, profile in self.profiles.items()},
                "config": asdict(self.config), "phase_config": asdict(self.phase_config), "observations": len(times),
                "phases": [asdict(row) for row in self.phase_timeline.result(end)],
                "viewpoint": [asdict(row) for row in self.view_timeline.result(end)],
                "findings": [asdict(item) for item in self.findings],
                "feedback": [asdict(item) for item in self.feedback.history], "repetitions": by_rep,
                "repetition_consistency": repetition_consistency(by_rep),
                "fatigue_related_movement_indicators": movement_trends(by_rep), "estimated_3d": self.world}


def comparable_repetitions(repetitions: list[dict]) -> dict:
    groups = defaultdict(list)
    for row in repetitions:
        if row["status"] == "measured":
            groups[(row["exercise"], row["viewpoint"], row["measurement_side"])].append(row)
    return groups


def repetition_consistency(repetitions: list[dict]) -> list[dict]:
    summary = []
    for (exercise, view, side), rows in comparable_repetitions(repetitions).items():
        if len(rows) < 2:
            continue
        for metric in ("range_deg", "duration_ms", "mean_speed_deg_s", "asymmetry_deg"):
            values = [row[metric] for row in rows if row[metric] is not None]
            if len(values) >= 2:
                med = median(values)
                summary.append({"exercise": exercise, "viewpoint": view, "side": side, "metric": metric,
                                "samples": len(values), "median": med,
                                "coefficient_of_variation": pstdev(values) / abs(med) if med else None,
                                "population_sd": pstdev(values)})
    return summary


def movement_trends(repetitions: list[dict]) -> list[dict]:
    trends = []
    for (exercise, view, side), rows in comparable_repetitions(repetitions).items():
        if len(rows) < 6:
            continue
        for metric, limit, direction in (("range_deg", .12, -1), ("duration_ms", .15, 1),
                                         ("mean_speed_deg_s", .15, -1), ("pause_ms", .20, 1),
                                         ("asymmetry_deg", .25, 1)):
            values = [row[metric] if metric != "pause_ms" else (row["movement_tempo_ms"] or {}).get("pause")
                      for row in rows]
            if None in values:
                continue
            n = len(values) // 3
            first, last = median(values[:n]), median(values[-n:])
            change = (last - first) / max(1., first)
            tolerance = 8 if metric.endswith("_deg") else 120 if metric.endswith("_ms") else 8
            trends.append({"exercise": exercise, "viewpoint": view, "side": side, "metric": metric,
                           "repetitions": len(values), "first_median": first, "last_median": last,
                           "relative_change": change, "coefficient_of_variation": pstdev(values) / max(1., abs(median(values))),
                           "observable_deterioration": change * direction >= limit and (last - first) * direction >= tolerance})
    return trends


def profiles_from_json(overrides: dict) -> dict[str, FormProfile]:
    if set(overrides) - set(FORM_PROFILES):
        raise ValueError("Unknown exercise in form profile overrides.")
    return {exercise: replace(profile, **overrides.get(exercise, {})) for exercise, profile in FORM_PROFILES.items()}

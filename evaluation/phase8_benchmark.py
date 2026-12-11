"""Score reviewed Phase 8 clips and compare CPU pose backends."""

import argparse
from collections import defaultdict
import csv
from dataclasses import asdict
import platform
from pathlib import Path
from statistics import mean
from time import perf_counter, perf_counter_ns

import cv2
import numpy as np
import psutil

from evaluation.phase8_metrics import frame_metrics, internal_boundaries, segment_metrics
from fitvision.coaching import CoachingConfig, MovementCoach
from fitvision.equipment.sources import file_digest, read_json, write_json
from fitvision.exercises import PROFILES
from fitvision.features import JOINT_TRIPLETS, FeatureExtractor
from fitvision.geometry import joint_angle
from fitvision.movement_geometry import point_confidence
from fitvision.movement_phases import PHASES, velocity_baseline
from fitvision.movenet import MOVENET_SHA256, MoveNetPoseEstimator
from fitvision.pose import MediaPipePoseEstimator, PoseConfig
from fitvision.recognition.live import CausalRecognizer
from fitvision.recognition.sequence import frame_vector
from fitvision.repetitions import RepCounter
from fitvision.video import OpenCVSource
from fitvision.workout_segments import Interval, Stillness, Timeline, WorkoutSegmenter

VIEWS = ("front", "side", "oblique", "unknown")
COMMON = {0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28}
JOINTS = tuple(name for name, triplet in JOINT_TRIPLETS.items() if set(triplet) <= COMMON)


def intervals(rows):
    result = [Interval(a, b, label, 1.) for a, b, label in rows]
    if any(row.start_ms < 0 or row.end_ms <= row.start_ms for row in result) or any(
            a.end_ms > b.start_ms for a, b in zip(result, result[1:])):
        raise ValueError("Reference intervals must be ordered and nonoverlapping.")
    return result


def label_at(reference, time, margin=0):
    return next((row.label for row in reference if row.start_ms + margin <= time < row.end_ms - margin), None)


def percentiles(values):
    return {"p50": float(np.median(values)), "p95": float(np.percentile(values, 95))} if values else None


def pose_pass(case, factory, *, coach_enabled: bool, predictor=None):
    path = Path(case["path"])
    if file_digest(path) != case["sha256"]:
        raise ValueError(f"Reference video has changed: {path}")
    profile = PROFILES.get(case.get("exercise"))
    extractor = FeatureExtractor()
    counter = RepCounter(profile) if profile else None
    coach = MovementCoach(CoachingConfig(trajectory_3d=coach_enabled)) if coach_enabled else None
    raw_baseline = Timeline()
    labels = intervals(case.get("phases", []))
    reference_view = case.get("view")
    segment_reference = intervals(case.get("segments", []))
    recognizers = {}
    if predictor is not None and segment_reference:
        recognizers = {name: (CausalRecognizer(predictor, predictor.confidence, smoothing_ms=smoothing),
                              WorkoutSegmenter(change_ms=change))
                       for name, smoothing, change in (("raw_window", 0, 0), ("smoothed", 350, 0),
                                                        ("smoothed_change", 350, 420))}
    process = psutil.Process()
    first_rss = process.memory_info().rss
    peak = first_rss
    initialization = perf_counter_ns()
    path_points = []
    jitters = []
    views, phase_truth, phase_pred, velocity_pred = [], [], [], []
    inference, stage = [], []
    counts, common_reads, angle_slots, started = 0, 0, 0, 0.
    sample_view_at = 0
    movement_ms = []
    prior = {}
    stillness = Stillness()
    results = {}
    reps = []
    with factory() as estimator, OpenCVSource(path) as source:
        init_ms = (perf_counter_ns() - initialization) / 1e6
        started = perf_counter()
        for frame in source.frames():
            time = frame.timestamp_ms
            if case.get("stop_ms") is not None and time > case["stop_ms"]:
                break
            begin = perf_counter_ns()
            pose = estimator.estimate(frame)
            inference.append(pose.inference_ns / 1e6)
            height, width = frame.bgr.shape[:2]
            features = extractor.extract(frame.index, time, pose.landmarks, width, height)
            common_reads += sum(p.index in COMMON and point_confidence(p) >= .5
                                and 0 <= p.x <= 1 and 0 <= p.y <= 1 for p in pose.landmarks)
            angles = {name: features.joints[name].raw_deg for name in JOINTS
                      if features.joints[name].raw_deg is not None}
            results[frame.index] = angles
            angle_slots += len(angles)
            current = {p.index: (p.x, p.y) for p in pose.landmarks if p.index in COMMON and point_confidence(p) >= .5
                       and 0 <= p.x <= 1 and 0 <= p.y <= 1}
            phase_label = label_at(labels, time, case.get("phase_guard_ms", 180))
            if phase_label == "rest" and path_points and path_points[-1][1] == "rest":
                for key, xy in current.items():
                    if key in prior:
                        jitters.append(float(np.linalg.norm(np.subtract(xy, prior[key]))))
            prior = current
            path_points.append((time, phase_label))
            if counter is not None and (event := counter.update(features, pose.landmarks)) is not None:
                counts += 1
                reps.append(event)
            if coach is not None:
                tick = perf_counter_ns()
                sample = coach.observe(case.get("exercise", "unknown"), features, pose, width, height)
                movement_ms.append((perf_counter_ns() - tick) / 1e6)
                if reference_view and time >= sample_view_at:
                    views.append(sample.view.label)
                    sample_view_at = time + 250
                baseline = velocity_baseline(case.get("exercise"), sample.phase.velocity_deg_s)
                raw_baseline.update(time, baseline)
                if phase_label is not None:
                    phase_truth.append(phase_label)
                    phase_pred.append(sample.phase.label)
                    velocity_pred.append(baseline)
            if recognizers:
                vector = frame_vector(features, pose.landmarks, width, height)
                still = stillness.update(features)
                for recognizer, segmenter in recognizers.values():
                    new = recognizer.observe(time, vector)
                    segmenter.update(time, new, still)
            stage.append((perf_counter_ns() - begin) / 1e6)
            if len(stage) % 10 == 1:
                peak = max(peak, process.memory_info().rss)
        elapsed = perf_counter() - started
    if not stage:
        raise ValueError(f"No decoded frames: {path}")
    output = {"frames": len(stage), "init_ms": init_ms, "inference_ms": percentiles(inference),
              "frame_processing_ms": percentiles(stage), "decode_and_analysis_fps": len(stage) / elapsed,
              "sampled_peak_rss_mib": peak / 1024**2, "peak_rss_increase_mib": (peak - first_rss) / 1024**2,
              "common_landmark_coverage": common_reads / (len(COMMON) * len(stage)),
              "common_angle_coverage": angle_slots / (len(JOINTS) * len(stage)),
              "rest_landmark_step": percentiles(jitters), "rest_joint_steps": len(jitters),
              "count": counts if counter is not None else None, "reference_repetitions": case.get("repetitions")}
    if coach is not None:
        last = path_points[-1][0]
        report = coach.report(reps)
        output.update({"coach_ms": percentiles(movement_ms), "view_predictions": views,
                       "phase_frames": {"expected": phase_truth, "state_machine": phase_pred, "velocity": velocity_pred},
                       "phase_boundary": {key: internal_boundaries(labels, predicted)
                                          for key, predicted in (("state_machine", coach.phase_timeline.result(last)),
                                                                 ("velocity", raw_baseline.result(last)))},
                       "rep_quality": [{"status": row["status"], "coverage": row["measurement_coverage"]}
                                       for row in report["repetitions"]],
                       "findings": len(report["findings"]), "feedback": len(report["feedback"]),
                       "world_frames": len(report["estimated_3d"]),
                       "projected_estimated_angle_gap_deg": percentiles([
                           abs(row["angles_deg"][name] - angle) for row in report["estimated_3d"]
                           for name, angle in row["projected_angles_deg"].items()])})
        output["workout_segmentation"] = {
            name: {**segment_metrics(segment_reference, segmenter.timeline.result(last)),
                   "internal_boundaries": internal_boundaries(segment_reference, segmenter.timeline.result(last)),
                   "intervals": [asdict(row) for row in segmenter.timeline.result(last)]}
            for name, (_, segmenter) in recognizers.items()}
    return output, results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--pose", type=Path, default=Path("models/pose_landmarker_lite.task"))
    parser.add_argument("--movenet", type=Path)
    parser.add_argument("--recognition", type=Path)
    parser.add_argument("--case", action="append", help="Limit this run to named cases.")
    args = parser.parse_args()
    cv2.setNumThreads(2)
    inventory = read_json(args.cohort)
    memberships = {}
    cases = [row for row in inventory["clips"] if not args.case or row["id"] in args.case]
    if args.case and {row["id"] for row in cases} != set(args.case):
        parser.error("Every selected case must exist in the reviewed cohort.")
    for row in cases:
        for key in ("group", "subject"):
            if memberships.setdefault((key, row[key]), row["split"]) != row["split"]:
                raise ValueError(f"{key} crosses benchmark splits.")
        if row["split"] != "test" or not row["provenance"] or not row["license"]:
            raise ValueError("This benchmark requires test evidence and source rights records.")
    if args.movenet and file_digest(args.movenet) != MOVENET_SHA256:
        raise ValueError("MoveNet model digest differs from the pinned model.")
    predictor = None
    if args.recognition:
        from fitvision.recognition.models import load_predictor
        predictor = load_predictor(args.recognition)
    mp = lambda world=False: MediaPipePoseEstimator(PoseConfig(args.pose), include_world=world)
    output = {"cohort_sha256": file_digest(args.cohort), "platform": platform.platform(),
              "pose_sha256": file_digest(args.pose), "cpu_threads": {"opencv": 2, "movenet": 2},
              "movenet_sha256": file_digest(args.movenet) if args.movenet else None,
              "recognition_sha256": file_digest(args.recognition) if args.recognition else None,
              "clips": {}, "source_groups": len({row["group"] for row in cases})}
    all_views, all_phases = [], defaultdict(list)
    for row in cases:
        if row.get("segmentation_only"):
            coached, _ = pose_pass(row, lambda: mp(True), coach_enabled=True, predictor=predictor)
            output["clips"][row["id"]] = {"group": row["group"], "mediapipe_phase8": coached}
            print(row["id"], "complete", flush=True)
            continue
        baseline, mp_angles = pose_pass(row, mp, coach_enabled=False)
        coached, _ = pose_pass(row, lambda: mp(True), coach_enabled=True, predictor=predictor)
        results = {"group": row["group"], "diagnostic": row.get("diagnostic"),
                   "mediapipe_baseline": baseline, "mediapipe_phase8": coached}
        angle_results = {"mediapipe": mp_angles}
        if args.movenet:
            moved, angles = pose_pass(row, lambda: MoveNetPoseEstimator(args.movenet), coach_enabled=False)
            results["movenet"] = moved
            angle_results["movenet"] = angles
            differences = [abs(a[name] - angles[i][name]) for i, a in mp_angles.items()
                           for name in a.keys() & angles.get(i, {}).keys()]
            results["cross_model_angle_agreement"] = {"pairs": len(differences),
                                                       "absolute_difference_deg": percentiles(differences)}
        if annotation_path := row.get("angle_reference"):
            with Path(annotation_path).open(encoding="utf-8", newline="") as stream:
                annotated = list(csv.DictReader(stream))
            results["hand_marked_projected_angle_error"] = {}
            for name, predictions in angle_results.items():
                errors = []
                for record in annotated:
                    estimate = predictions.get(int(record["frame"]), {}).get(record["joint"])
                    if estimate is not None:
                        reference = joint_angle(*[(float(record[point + "x"]), float(record[point + "y"]))
                                                  for point in ("a", "b", "c")])
                        errors.append(abs(reference - estimate))
                results["hand_marked_projected_angle_error"][name] = {
                    "annotated": len(annotated), "matched": len(errors), "mae_deg": mean(errors) if errors else None}
        if row.get("view"):
            all_views.extend((row["view"], label) for label in coached["view_predictions"])
        for name, values in coached["phase_frames"].items():
            all_phases[name].extend(values)
        output["clips"][row["id"]] = results
        print(row["id"], "complete", flush=True)
    output["viewpoint_confusion"] = frame_metrics([a for a, _ in all_views], [b for _, b in all_views], VIEWS)
    output["phase_classification"] = {name: frame_metrics(all_phases["expected"], all_phases[name], PHASES)
                                      for name in ("state_machine", "velocity")}
    write_json(args.output, output)


if __name__ == "__main__":
    main()

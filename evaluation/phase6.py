"""Benchmark the dashboard analysis backend on one clip with paired settings."""

import argparse
import hashlib
import json
import platform
from collections import defaultdict
from functools import wraps
from pathlib import Path
from statistics import mean, median
from time import perf_counter_ns
from unittest.mock import patch

from fitvision.adaptive import AdaptiveRepCounter
from fitvision.recognition.models import Predictor, load_predictor
from fitvision.repetitions import RepCounter
from fitvision.workout import analyze_video


def measure(data, extension, exercise, counting, pose_model, checkpoint):
    calls = defaultdict(list)

    def timed(method, stage):
        @wraps(method)
        def wrapper(*args, **kwargs):
            started = perf_counter_ns()
            result = method(*args, **kwargs)
            calls[stage].append((perf_counter_ns() - started) / 1_000_000)
            return result

        return wrapper

    with (patch.object(RepCounter, "update", timed(RepCounter.update, "counter")),
          patch.object(AdaptiveRepCounter, "update", timed(AdaptiveRepCounter.update, "counter")),
          patch.object(Predictor, "probabilities", timed(Predictor.probabilities, "classifier"))):
        started = perf_counter_ns()
        result = analyze_video(data, extension, exercise, counting, pose_model, checkpoint)
        elapsed_s = (perf_counter_ns() - started) / 1_000_000_000
    metrics = result.metrics
    return {
        "frames": metrics.frames,
        "frames_with_pose": metrics.frames_with_pose,
        "repetitions": result.summary.repetitions,
        "primary_coverage": result.summary.measurement_coverage,
        "route": getattr(result.summary, "routed_label", None),
        "accepted_windows": getattr(result.summary, "accepted_windows", None),
        "pose_mean_ms": metrics.mean_inference_ms,
        "feature_mean_ms": metrics.mean_feature_ms,
        "counter_mean_ms": mean(calls["counter"]) if calls["counter"] else None,
        "classifier_mean_ms": mean(calls["classifier"]) if calls["classifier"] else None,
        "counter_calls": len(calls["counter"]),
        "classifier_calls": len(calls["classifier"]),
        "frame_loop_fps": metrics.processing_fps,
        "analysis_seconds": elapsed_s,
        "analysis_fps": metrics.frames / elapsed_s,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("checkpoint", type=Path, help="local recognition checkpoint")
    parser.add_argument("output", type=Path, help="unused JSON output path")
    parser.add_argument("--pose-model", type=Path, default=Path("models/pose_landmarker_lite.task"))
    parser.add_argument("--exercise", default="squat")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose an unused output path.")

    data = args.video.read_bytes()
    extension = args.video.suffix.lstrip(".").lower()
    load_predictor(args.checkpoint)  # Pay the one-time PyTorch initialization cost before the trials.
    configs = {"manual-fixed": (args.exercise, "fixed"),
               "manual-adaptive": (args.exercise, "adaptive"), "automatic-fixed": ("auto", "fixed")}
    trials = {name: [] for name in configs}
    for offset in range(len(configs)):
        order = list(configs)
        for name in order[offset:] + order[:offset]:
            exercise, counting = configs[name]
            trial = measure(data, extension, exercise, counting, args.pose_model, args.checkpoint)
            trials[name].append(trial)
            print(f"{name} trial {offset + 1}: {trial['analysis_fps']:.2f} FPS", flush=True)
    fields = ("pose_mean_ms", "feature_mean_ms", "counter_mean_ms", "classifier_mean_ms",
              "frame_loop_fps", "analysis_seconds", "analysis_fps")
    medians = {}
    for name, runs in trials.items():
        medians[name] = {}
        for field in fields:
            values = [run[field] for run in runs if run[field] is not None]
            medians[name][field] = median(values) if values else None
    report = {"platform": platform.platform(), "cpu": platform.processor(), "python": platform.python_version(),
              "video": args.video.name, "video_sha256": hashlib.sha256(data).hexdigest(),
              "pose_sha256": hashlib.sha256(args.pose_model.read_bytes()).hexdigest(),
              "checkpoint": args.checkpoint.name,
              "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
              "trials": trials, "median": medians}
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()

"""Prepare and compare fixed and adaptive counters on identical inputs."""

import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path
from statistics import mean

from phase3 import ANNOTATIONS as PHASE3_ANNOTATIONS
from phase3 import prepare

ANNOTATIONS = Path(__file__).with_name("phase31_annotations.csv")
NEW_CLIPS = {
    "ez-curl": ("curl-colossus.webm", 42.70, 49.82),
    "straight-curl": ("curl-colossus.webm", 104.0, 113.83),
    "home-press": ("press-home.webm", 18.50, 36.90),
    "bodyweight-squat": ("squat-daniel.gif", 0.0, 2.72),
    "press-idle": ("press-home.webm", 2.0, 9.5),
}
NEW_EXERCISES = ("bicep-curl", "bicep-curl", "shoulder-press", "squat", "shoulder-press")
TOLERANCE_MS = 700
TIMING_MIN_IOU = 0.3


def read_labels(path):
    labels = {}
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            intervals = labels.setdefault(row["clip"], [])
            if row["start_ms"]:
                start, end = int(row["start_ms"]), int(row["end_ms"])
                if not 0 <= start < end:
                    raise ValueError(f"Invalid interval in {path}: {row}")
                intervals.append((start, end))
    return labels


def match_intervals(references, predictions, *, strict):
    """Match in order. Maximize count, then minimize boundary error or maximize IoU."""
    references, predictions = sorted(references), sorted(predictions)
    previous = [(0, 0, ())] * (len(predictions) + 1)
    for start, end in references:
        current = [(0, 0, ())]
        for j, (p_start, p_end) in enumerate(predictions, start=1):
            start_error, end_error = abs(start - p_start), abs(end - p_end)
            intersection = max(0, min(end, p_end) - max(start, p_start))
            iou = intersection / (max(end, p_end) - min(start, p_start))
            match = max(start_error, end_error) <= TOLERANCE_MS if strict else iou >= TIMING_MIN_IOU
            candidates = [current[-1], previous[j]]
            if match:
                n, quality, pairs = previous[j - 1]
                weight = -(start_error + end_error) if strict else iou
                pair = ((start, end), start_error, end_error)
                candidates.append((n + 1, quality + weight, pairs + (pair,)))
            current.append(max(candidates, key=lambda candidate: candidate[:2]))
        previous = current
    return previous[-1][2]


def run_clip(video, model, exercise, algorithm, manifest_row):
    from fitvision.adaptive import AdaptiveRepCounter
    from fitvision.exercises import load_profile
    from fitvision.features import FeatureExtractor
    from fitvision.pipeline import RunMetrics, process_stream
    from fitvision.pose import MediaPipePoseEstimator, PoseConfig
    from fitvision.repetitions import RepCounter
    from fitvision.video import OpenCVSource

    profile = load_profile(exercise)
    counter = RepCounter(profile) if algorithm == "fixed" else AdaptiveRepCounter(profile)
    metrics = RunMetrics()
    events = []
    with OpenCVSource(video) as capture, MediaPipePoseEstimator(PoseConfig(model)) as estimator:
        process_stream(capture.frames(), estimator, lambda *_: True, metrics,
                       feature_extractor=FeatureExtractor(), rep_counter=counter, consume_rep=events.append)
    record = {
        **manifest_row, "algorithm": algorithm,
        "events": [asdict(event) for event in events],
        "summary": asdict(counter.summary()),
        "timing": asdict(metrics),
    }
    print(f"{manifest_row['clip']:<18} {algorithm:<8} count={counter.repetitions} "
          f"FPS={metrics.processing_fps:.2f} counter_ms={metrics.mean_counter_ms:.3f}", flush=True)
    return record


def benchmark(directory, output, model, split):
    phase3 = Path("artifacts/phase3")
    diagnostic = {key: (phase3 / f"{key}-eval.avi", exercise)
                  for key, exercise in zip(("curl", "press", "squat"),
                                           ("bicep-curl", "shoulder-press", "squat"), strict=True)}
    new = {key: (directory / f"{key}-eval.avi", exercise)
           for key, exercise in zip(NEW_CLIPS, NEW_EXERCISES, strict=True)}
    datasets = (
        ("development", {"dev": (Path("artifacts/squat.webm"), "squat")},
         read_labels(PHASE3_ANNOTATIONS)),
        ("diagnostic", diagnostic, read_labels(PHASE3_ANNOTATIONS)),
        ("evaluation", new, read_labels(ANNOTATIONS)),
    )
    with output.open("x", encoding="utf-8") as stream:
        results = []
        for name, clips, labels in datasets:
            if split != "all" and split != name:
                continue
            for index, (clip, (video, exercise)) in enumerate(clips.items()):
                # Pair the runs and alternate which algorithm goes first.
                order = ("fixed", "adaptive") if index % 2 == 0 else ("adaptive", "fixed")
                for algorithm in order:
                    row = dict(split=name, clip=clip, exercise=exercise,
                               video=str(video), references=labels[clip])
                    results.append(run_clip(video, model, exercise, algorithm, row))
        json.dump(results, stream, indent=2, allow_nan=False)
        stream.write("\n")


def score(records):
    groups = {}
    timing_by_group = {}
    for row in records:
        groups.setdefault((row["split"], row["algorithm"]), []).append(row)
    for (split, algorithm), rows in sorted(groups.items()):
        errors, timing_pairs, strict_pairs = [], [], []
        overlap_by_reference = {}
        predicted = reference = frames = elapsed = counter_ns = valid = 0
        overlap_false_positives = 0
        for row in rows:
            labels = row["references"]
            events = [(event["start_ms"], event["end_ms"]) for event in row["events"]]
            strict = match_intervals(labels, events, strict=True)
            overlap = match_intervals(labels, events, strict=False)
            timing_pairs.extend((start, end) for _, start, end in overlap)
            overlap_by_reference.update({(row["clip"], label): (start, end)
                                         for label, start, end in overlap})
            strict_pairs.extend(strict)
            error = abs(len(labels) - len(events))
            errors.append(error)
            predicted += len(events)
            reference += len(labels)
            overlap_false_positives += len(events) - len(overlap)
            summary, timer = row["summary"], row["timing"]
            frames += timer["frames"]
            elapsed += timer["elapsed_ns"]
            counter_ns += timer["counter_total_ns"]
            valid += summary["valid_frames"]
            coverage = summary["valid_frames"] / timer["frames"]
            print(f"{split}/{algorithm}/{row['clip']}: {len(events)}/{len(labels)} "
                  f"err={error} tp={len(strict)} fp={len(events)-len(strict)} "
                  f"coverage={coverage:.2%} FPS={timer['frames']*1e9/timer['elapsed_ns']:.2f} "
                  f"counter_ms={timer['counter_total_ns']/timer['frames']/1e6:.3f} "
                  f"targets={summary.get('range_target_repetitions', 'n/a')}")
            print(f"  annotations={labels} predicted={events} overlap timing errors={overlap}")
        matched = len(strict_pairs)
        precision = f"{matched / predicted:.3f}" if predicted else "undefined"
        recall = f"{matched / reference:.3f}" if reference else "undefined"
        f1 = f"{2 * matched / (predicted + reference):.3f}" if predicted + reference else "undefined"
        start_mae, end_mae = (map(mean, zip(*timing_pairs)) if timing_pairs else ("n/a", "n/a"))
        timing_by_group.setdefault(split, {})[algorithm] = overlap_by_reference
        print(f"{split}/{algorithm}: MAE={mean(errors):.3f} P={precision} R={recall} F1={f1} "
              f"tp={matched}/{reference} FP={predicted-matched} overlap_FP={overlap_false_positives} "
              f"start_mae_ms={start_mae} end_mae_ms={end_mae} pairs={len(timing_pairs)} "
              f"coverage={valid/frames:.3%} FPS={frames*1e9/elapsed:.2f} counter_ms={counter_ns/frames/1e6:.3f}")
    for split, paired in sorted(timing_by_group.items()):
        if "fixed" not in paired or "adaptive" not in paired:
            continue
        shared = paired["fixed"].keys() & paired["adaptive"].keys()
        if not shared:
            continue
        for algorithm in ("fixed", "adaptive"):
            onset, end = map(mean, zip(*(paired[algorithm][label] for label in shared)))
            print(f"{split}/{algorithm}: shared timing labels={len(shared)} "
                  f"start_mae_ms={onset:.1f} end_mae_ms={end:.1f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "benchmark", "score"))
    parser.add_argument("--directory", type=Path, default=Path("artifacts/phase31"))
    parser.add_argument("--results", type=Path, default=Path("artifacts/phase31/comparison.json"))
    parser.add_argument("--model", type=Path, default=Path("models/pose_landmarker_lite.task"))
    parser.add_argument("--split", choices=("all", "development", "diagnostic", "evaluation"), default="all")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.directory, NEW_CLIPS)
    elif args.action == "benchmark":
        benchmark(args.directory, args.results, args.model, args.split)
    else:
        score(json.loads(args.results.read_text(encoding="utf-8")))

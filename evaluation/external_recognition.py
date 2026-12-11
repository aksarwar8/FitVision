"""Evaluate the frozen V1 pose-only classifiers on licensed, separate-source clips."""

import argparse
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from fitvision.equipment.sources import file_digest, write_json
from fitvision.recognition.dataset import prepare, read_manifest
from fitvision.recognition.models import KINDS, load_predictor
from fitvision.recognition.sequence import CLASSES, FEATURE_COUNT, WindowSpec
from fitvision.recognition.training import classification_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--models", type=Path, default=Path("artifacts/phase4/models"))
    parser.add_argument("--pose", type=Path, default=Path("models/pose_landmarker_lite.task"))
    args = parser.parse_args()
    segments = read_manifest(args.manifest)
    if any(row.split != "test" or not row.subject_id for row in segments):
        raise ValueError("The frozen external diagnostic requires test-only segments with subject IDs.")
    args.output.mkdir(parents=True, exist_ok=False)
    windows = args.output / "windows.npz"
    prepare(segments, args.pose, windows, WindowSpec())
    with np.load(windows, allow_pickle=False) as archive:
        x, y, source = (archive[name] for name in ("values", "y", "source"))
    if set(y) != set(range(len(CLASSES))):
        raise ValueError("The external diagnostic must include full windows for all four classes.")
    coverage = np.isfinite(x).mean(axis=(1, 2))
    report = {"scope": "frozen checkpoints, source-distinct external diagnostic",
              "manifest_sha256": file_digest(args.manifest), "windows": len(x),
              "source_groups": len(set(source)), "subjects": len({row.subject_id for row in segments}),
              "mean_window_coverage": float(coverage.mean()), "models": {}}
    for kind in KINDS:
        path = args.models / f"{kind}.pt"
        predictor = load_predictor(path)
        p = predictor.probabilities(x)
        item = classification_report(y, p, coverage, predictor.confidence, predictor.min_coverage)
        item["checkpoint_sha256"] = file_digest(path)
        item["groups"] = {}
        for name in sorted(set(source)):
            selected = source == name
            details = classification_report(y[selected], p[selected], coverage[selected],
                                            predictor.confidence, predictor.min_coverage)
            item["groups"][str(name)] = {k: details[k] for k in ("accuracy", "coverage", "forced_accuracy")}
            item["groups"][str(name)]["windows"] = int(selected.sum())
            item["groups"][str(name)]["forced_prediction_counts"] = dict(
                zip(CLASSES, np.bincount(p[selected].argmax(axis=1), minlength=len(CLASSES)).tolist())
            )
        z = np.abs((x - predictor.scale.mean) / predictor.scale.std)
        item["values_outside_training_scaler_clip_fraction"] = float(np.count_nonzero(z > 8) / np.isfinite(x).sum())
        assert predictor.scale.mean.shape == (FEATURE_COUNT,)
        for _ in range(5):
            predictor.probabilities(x[:1])
        timings = []
        for row in x:
            start = perf_counter_ns()
            predictor.probabilities(row[None])
            timings.append((perf_counter_ns() - start) / 1e6)
        item["classifier_p50_ms"] = float(np.median(timings))
        item["classifier_p95_ms"] = float(np.percentile(timings, 95))
        report["models"][kind] = item
    write_json(args.output / "metrics.json", report)


if __name__ == "__main__":
    main()

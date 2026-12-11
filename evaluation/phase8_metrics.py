"""Temporal evaluation with one-to-one label-aware matching."""

from collections import Counter
from statistics import mean

import numpy as np

from fitvision.tracking import assign
from fitvision.workout_segments import Interval


def temporal_iou(a: Interval, b: Interval) -> float:
    intersect = max(0, min(a.end_ms, b.end_ms) - max(a.start_ms, b.start_ms))
    union = max(a.end_ms, b.end_ms) - min(a.start_ms, b.start_ms)
    return intersect / union if union else 0.


def segment_metrics(reference, predicted, threshold=.50):
    truth = [row for row in reference if row.label != "unscored"]
    estimates = [row for row in predicted if row.label != "unscored"]
    # Mask unreviewed regions. Matching is against clipped predictions in reviewed spans.
    spans = []
    for item in sorted(truth, key=lambda row: row.start_ms):
        if spans and item.start_ms <= spans[-1][1]:
            spans[-1] = (spans[-1][0], max(spans[-1][1], item.end_ms))
        else:
            spans.append((item.start_ms, item.end_ms))
    estimates = [Interval(max(start, item.start_ms), min(end, item.end_ms), item.label, item.confidence)
                 for item in estimates for start, end in spans if max(start, item.start_ms) < min(end, item.end_ms)]
    weights = np.zeros((len(truth), len(estimates)))
    for i, actual in enumerate(truth):
        for j, estimate in enumerate(estimates):
            if actual.label == estimate.label:
                weights[i, j] = temporal_iou(actual, estimate)
    # Reward the number matched first and the total overlap second.
    matches = assign(np.where(weights >= threshold, 1 + weights / (1 + len(truth)), 0.), 1.)
    precision = len(matches) / len(estimates) if estimates else 0.
    recall = len(matches) / len(truth) if truth else 0.
    errors = [abs(getattr(truth[i], side) - getattr(estimates[j], side)) for i, j in matches
              for side in ("start_ms", "end_ms")]
    unions, intersections = Counter(), Counter()
    for item in truth + estimates:
        unions[item.label] += item.end_ms - item.start_ms
    for actual in truth:
        for estimate in estimates:
            if actual.label == estimate.label:
                overlap = max(0, min(actual.end_ms, estimate.end_ms) - max(actual.start_ms, estimate.start_ms))
                unions[actual.label] -= overlap
                intersections[actual.label] += overlap
    return {
        "reference_segments": len(truth), "predicted_segments": len(estimates), "matches": len(matches),
        "precision": precision, "recall": recall, "f1": 2 * precision * recall / (precision + recall)
        if precision + recall else 0., "iou_threshold": threshold,
        "matched_mean_temporal_iou": mean(float(weights[i, j]) for i, j in matches) if matches else None,
        "time_iou_by_label": {name: intersections[name] / length for name, length in unions.items() if length > 0},
        "boundary_mae_ms": mean(errors) if errors else None,
        "boundary_samples": len(errors),
    }


def frame_metrics(expected, observed, names):
    if len(expected) != len(observed):
        raise ValueError("Frame reference and prediction lengths differ.")
    index = {name: i for i, name in enumerate(names)}
    matrix = np.zeros((len(names), len(names)), dtype=int)
    for truth, guess in zip(expected, observed, strict=True):
        matrix[index[truth], index[guess]] += 1
    tp, actual, predicted = matrix.diagonal(), matrix.sum(axis=1), matrix.sum(axis=0)
    supported = actual > 0
    f1 = np.divide(2 * tp, actual + predicted, out=np.zeros(len(names)), where=(actual + predicted > 0))
    return {"labels": names, "confusion_rows_truth": matrix.tolist(), "samples": len(expected),
            "accuracy": float(tp.sum() / len(expected)) if expected else None,
            "macro_f1": float(f1[supported].mean()) if supported.any() else None,
            "unknown_fraction": observed.count("unknown") / len(observed) if observed else None}


def internal_boundaries(reference, predicted, tolerance_ms=850):
    """Match internal labeled changes; reference clip edges are excluded."""
    def changes(rows):
        return [(b.start_ms, a.label, b.label) for a, b in zip(rows, rows[1:])
                if a.end_ms == b.start_ms and a.label != b.label
                and "unknown" not in (a.label, b.label) and "unscored" not in (a.label, b.label)]

    truth, estimates = changes(reference), changes(predicted)
    weights = np.zeros((len(truth), len(estimates)))
    for i, (a, x, y) in enumerate(truth):
        for j, (b, u, v) in enumerate(estimates):
            if (x, y) == (u, v) and abs(a - b) <= tolerance_ms:
                weights[i, j] = 1. + (1 - abs(a - b) / tolerance_ms) / (1 + len(truth))
    pairs = assign(weights, 1.)
    return {"reference_changes": len(truth), "predicted_changes": len(estimates), "matches": len(pairs),
            "absolute_error_sum_ms": sum(abs(truth[i][0] - estimates[j][0]) for i, j in pairs),
            "mae_ms": mean(abs(truth[i][0] - estimates[j][0]) for i, j in pairs) if pairs else None,
            "tolerance_ms": tolerance_ms}

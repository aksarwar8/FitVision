"""Small-cohort paired statistics with source groups as the resampling unit."""

import numpy as np


def paired_bootstrap(groups, statistic, *, seed=9, draws=2000):
    """Resample complete group row indices and pass them to a paired statistic."""
    groups = np.asarray(groups)
    unique = np.unique(groups)
    if not len(unique) or draws < 1:
        raise ValueError("At least one source group and draw are required.")
    partitions = [np.flatnonzero(groups == key) for key in unique]
    rng = np.random.default_rng(seed)
    observed = float(statistic(np.arange(len(groups))))
    bounds = None
    if len(unique) > 1:
        samples = np.array([statistic(np.concatenate([partitions[i] for i in rng.integers(0, len(unique), len(unique))]))
                            for _ in range(draws)], dtype=float)
        samples = samples[np.isfinite(samples)]
        if samples.size:
            bounds = np.percentile(samples, [2.5, 97.5]).tolist()
    return {"estimate": observed, "percentile_95": bounds, "groups": len(unique), "draws": draws}


def pareto(rows, *, accuracy, latency):
    return [r for r in rows if not any(
        s[accuracy] >= r[accuracy] and s[latency] <= r[latency]
        and (s[accuracy] > r[accuracy] or s[latency] < r[latency]) for s in rows)]


def selective_curve(labels, predicted, confidence, thresholds):
    labels, predicted, confidence = map(np.asarray, (labels, predicted, confidence))
    if labels.shape != predicted.shape or labels.shape != confidence.shape or not labels.size:
        raise ValueError("Selective metrics need aligned labels, predictions, and confidence.")
    rows = []
    for threshold in thresholds:
        accepted = np.isfinite(confidence) & (confidence >= threshold) & (predicted != "unknown")
        rows.append({"threshold": threshold, "coverage": float(accepted.mean()),
                     "selective_accuracy": float((predicted[accepted] == labels[accepted]).mean()) if accepted.any() else None})
    return rows

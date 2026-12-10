"""Reproducible supervised training and independent test evaluation."""

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .dataset import SPLITS
from .models import KINDS, Predictor, build_model, load_predictor, metadata
from .sequence import CLASSES, FEATURE_COUNT, FEATURE_VERSION, FeatureScale, WindowSpec, aggregate

LABELS = list(range(len(CLASSES)))
UNKNOWN = len(CLASSES)


@dataclass(frozen=True, slots=True)
class TrainConfig:
    seed: int = 1701
    epochs: int = 30
    patience: int = 7
    batch: int = 64
    hidden: int = 32
    dropout: float = 0.2
    learning_rate: float = 0.001
    threads: int = 1
    min_coverage: float = 0.25
    confidence: float = 0.6

    def __post_init__(self) -> None:
        if min(self.epochs, self.patience, self.batch, self.hidden, self.threads) < 1:
            raise ValueError("Training dimensions, epochs, patience and thread count must be positive.")
        if not 0 <= self.seed < 2**32 or not 0 < self.min_coverage <= 1 or not 0 <= self.confidence <= 1:
            raise ValueError("Invalid seed, coverage or confidence.")
        if not np.isfinite(self.learning_rate) or self.learning_rate <= 0 or not 0 <= self.dropout < 1:
            raise ValueError("Invalid learning rate or dropout.")


def _seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def validate_archive(data: dict, spec: WindowSpec) -> None:
    x, y, splits = data["values"], data["y"], data["split"]
    if x.ndim != 3 or x.shape[1:] != (spec.frames, FEATURE_COUNT):
        raise ValueError("Invalid temporal archive feature dimensions.")
    if data["observed"].dtype != np.bool_ or not np.array_equal(data["observed"], np.isfinite(x)):
        raise ValueError("Temporal archive mask does not match observed feature values.")
    if y.shape != (len(x),) or splits.shape != y.shape or not np.issubdtype(y.dtype, np.integer):
        raise ValueError("Invalid temporal archive labels or split shape.")
    if not np.isin(y, LABELS).all() or not np.isin(splits, SPLITS).all():
        raise ValueError("Invalid temporal archive split or class value.")
    for field in ("subject", "source"):
        if data[field].shape != y.shape:
            raise ValueError(f"Invalid {field} metadata shape.")
        assignments = {}
        for key, split in zip(data[field], splits, strict=True):
            if field == "source" and not key:
                raise ValueError("Every archived window requires an original-video ID.")
            if key and assignments.setdefault(key, split) != split:
                raise ValueError(f"Split leakage for archive {field} {key}.")
    for name in SPLITS:
        if set(y[splits == name]) != set(LABELS):
            raise ValueError(f"Split {name!r} must include real windows from all four classes.")


def _fit_temporal(
    kind: str, checkpoint: dict, path: Path, train_x, train_y, val_x, val_y, config: TrainConfig
) -> list[dict]:
    _seed(config.seed)
    model = build_model(kind, config.hidden, config.dropout)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    weights = len(train_y) / (len(CLASSES) * np.bincount(train_y, minlength=len(CLASSES)))
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32))
    dataset = TensorDataset(torch.from_numpy(train_x), torch.from_numpy(train_y))
    loader = DataLoader(dataset, batch_size=config.batch, shuffle=True,
                        generator=torch.Generator().manual_seed(config.seed))
    validation = torch.from_numpy(val_x)
    best_score, wait = (-1.0, -float("inf")), 0
    history = []
    for epoch in range(1, config.epochs + 1):
        model.train()
        loss_total = 0.0
        for features, labels in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(features), labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            loss_total += loss.item() * len(labels)
        model.eval()
        with torch.inference_mode():
            logits = torch.cat([model(batch) for batch in validation.split(config.batch)])
            predicted = logits.argmax(dim=-1).numpy()
            val_loss = nn.functional.cross_entropy(logits, torch.from_numpy(val_y)).item()
        f1 = f1_score(val_y, predicted, labels=LABELS, average="macro", zero_division=0)
        history.append(dict(epoch=epoch, train_loss=loss_total / len(train_y),
                            val_loss=val_loss, val_macro_f1=f1))
        if (f1, -val_loss) > best_score:
            best_score, wait = (f1, -val_loss), 0
            temporary = path.with_suffix(".tmp")
            torch.save({**checkpoint, "state": model.state_dict(), "best_epoch": epoch,
                        "hidden": config.hidden, "dropout": config.dropout}, temporary)
            temporary.replace(path)
        else:
            wait += 1
            if wait >= config.patience:
                break
    return history


def classification_report(
    y: np.ndarray, probabilities: np.ndarray, measurement_coverage: np.ndarray,
    confidence: float, min_coverage: float,
) -> dict:
    forced = probabilities.argmax(axis=1)
    accepted = (probabilities.max(axis=1) >= confidence) & (measurement_coverage >= min_coverage)
    predicted = np.where(accepted, forced, UNKNOWN)
    precision, recall, _, support = precision_recall_fscore_support(
        y, predicted, labels=LABELS, zero_division=0
    )
    return {
        "accuracy": accuracy_score(y, predicted),
        "macro_f1": f1_score(y, predicted, labels=LABELS, average="macro", zero_division=0),
        "forced_accuracy": accuracy_score(y, forced),
        "forced_macro_f1": f1_score(y, forced, labels=LABELS, average="macro", zero_division=0),
        "coverage": float(accepted.mean()), "abstention_rate": float((~accepted).mean()),
        "accuracy_when_accepted": accuracy_score(y[accepted], predicted[accepted]) if accepted.any() else None,
        "confusion_matrix": confusion_matrix(y, predicted, labels=LABELS + [UNKNOWN]).tolist(),
        "confusion_labels": list(CLASSES) + ["unknown"],
        "per_class": {name: {"precision": float(p), "recall": float(r), "support": int(n)}
                      for name, p, r, n in zip(CLASSES, precision, recall, support, strict=True)},
    }


def _group_scores(y, probabilities, coverage, groups, config: TrainConfig) -> dict:
    scores = {}
    for group in sorted(set(groups) - {""}):
        mask = groups == group
        report = classification_report(y[mask], probabilities[mask], coverage[mask],
                                       config.confidence, config.min_coverage)
        scores[group] = {"windows": int(mask.sum()),
                         **{key: report[key] for key in ("accuracy", "forced_accuracy", "coverage")}}
    return scores


def _evaluate(predictor: Predictor, x, y, subjects, sources, config: TrainConfig) -> dict:
    probabilities = np.concatenate([predictor.probabilities(x[i:i + config.batch])
                                    for i in range(0, len(x), config.batch)])
    coverage = np.isfinite(x).mean(axis=(1, 2))
    report = classification_report(y, probabilities, coverage,
                                   config.confidence, config.min_coverage)
    report["per_subject"] = _group_scores(y, probabilities, coverage, subjects, config)
    report["per_source"] = _group_scores(y, probabilities, coverage, sources, config)
    for _ in range(20):
        predictor.probabilities(x[:1])
    elapsed = []
    for i in range(100):
        window = x[i % len(x):i % len(x) + 1]
        start = perf_counter_ns()
        predictor.probabilities(window)
        elapsed.append((perf_counter_ns() - start) / 1e6)
    report.update(parameters=predictor.parameters, inference_ms_median=float(np.median(elapsed)),
                  inference_ms_p95=float(np.quantile(elapsed, 0.95)), inference_samples=len(elapsed))
    return report


def train(archive: Path, output: Path, config: TrainConfig, kinds: tuple[str, ...] = KINDS) -> dict:
    with np.load(archive, allow_pickle=False) as arrays:
        data = {key: arrays[key] for key in ("values", "observed", "y", "split", "subject", "source")}
        preparation = json.loads(arrays["metadata"].item())
    if preparation["feature_version"] != FEATURE_VERSION:
        raise ValueError("Temporal archive feature version does not match.")
    spec = WindowSpec(**preparation["window"])
    validate_archive(data, spec)
    x, y, split = data["values"].astype(np.float32, copy=False), data["y"].astype(np.int64), data["split"]
    reliable = np.isfinite(x).mean(axis=(1, 2)) >= config.min_coverage
    train_set = (split == "train") & reliable
    if set(y[train_set]) != set(LABELS):
        raise ValueError("Each class needs at least one training window with usable measurements.")
    output.mkdir()
    torch.set_num_threads(config.threads)
    torch.use_deterministic_algorithms(True)
    _seed(config.seed)
    scale = FeatureScale.fit(x[train_set])
    train_x, train_y = scale.encode(x[train_set]), y[train_set]
    val_raw, val_y = x[split == "val"], y[split == "val"]
    val_x = scale.encode(val_raw)
    test_set = split == "test"
    test_x, test_y = x[test_set], y[test_set]
    report = {"training": asdict(config), "data": preparation,
              "usable_training_windows": int(train_set.sum()), "models": {}}
    for kind in kinds:
        path = output / f"{kind}.pt"
        checkpoint = metadata(kind, spec, scale, config.min_coverage)
        checkpoint.update(seed=config.seed, confidence=config.confidence)
        history = []
        if kind == "logistic":
            estimator = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=config.seed)
            estimator.fit(aggregate(train_x), train_y)
            torch.save({**checkpoint, "weight": torch.tensor(estimator.coef_, dtype=torch.float32),
                        "bias": torch.tensor(estimator.intercept_, dtype=torch.float32)}, path)
        else:
            history = _fit_temporal(kind, checkpoint, path, train_x, train_y, val_x, val_y, config)
        predictor = load_predictor(path, threads=config.threads)
        validation = classification_report(val_y, predictor.probabilities(val_raw),
                                           np.isfinite(val_raw).mean(axis=(1, 2)),
                                           config.confidence, config.min_coverage)
        report["models"][kind] = {"best_epoch": predictor.best_epoch, "history": history,
                                  "validation": validation,
                                  "test": _evaluate(predictor, test_x, test_y,
                                                    data["subject"][test_set], data["source"][test_set], config)}
        print(f"{kind}: independent test macro F1 {report['models'][kind]['test']['macro_f1']:.3f}",
              flush=True)
    with (output / "metrics.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return report

"""Small CPU models and weights-only FitVision checkpoints."""

from dataclasses import asdict
from pathlib import Path
from pickle import UnpicklingError

import numpy as np
import torch
from torch import nn

from .sequence import CLASSES, FEATURE_COUNT, FEATURE_VERSION, FeatureScale, Vector, WindowSpec, aggregate

KINDS = ("logistic", "gru", "cnn")
INPUTS = FEATURE_COUNT * 2


class GRUClassifier(nn.Module):
    def __init__(self, hidden: int, dropout: float) -> None:
        super().__init__()
        self.gru = nn.GRU(INPUTS, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, len(CLASSES)))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        _, state = self.gru(inputs)
        return self.head(state[-1])


class TemporalCNN(nn.Module):
    def __init__(self, hidden: int, dropout: float) -> None:
        super().__init__()
        self.temporal = nn.Sequential(
            nn.Conv1d(INPUTS, hidden, 5, padding=2), nn.ReLU(), nn.Dropout(dropout),
            nn.Conv1d(hidden, hidden, 5, dilation=2, padding=4), nn.ReLU(),
        )
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * hidden, len(CLASSES)))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        steps = self.temporal(inputs.transpose(1, 2))
        return self.head(torch.cat((steps.mean(dim=-1), steps.amax(dim=-1)), dim=1))


def build_model(kind: str, hidden: int, dropout: float) -> nn.Module:
    if not 1 <= hidden <= 512 or not 0 <= dropout < 1:
        raise ValueError("Hidden size must be 1–512 and dropout must be in [0, 1).")
    if kind == "gru":
        return GRUClassifier(hidden, dropout)
    if kind == "cnn":
        return TemporalCNN(hidden, dropout)
    raise ValueError(f"Unknown temporal model {kind!r}.")


class Predictor:
    def __init__(self, checkpoint: dict) -> None:
        if (checkpoint.get("feature_version") != FEATURE_VERSION
                or tuple(checkpoint.get("classes", ())) != CLASSES):
            raise ValueError("Recognition checkpoint uses an incompatible feature or label schema.")
        self.kind = checkpoint["kind"]
        self.best_epoch = checkpoint.get("best_epoch")
        self.spec = WindowSpec(**checkpoint["window"])
        self.scale = FeatureScale(checkpoint["mean"].numpy(), checkpoint["std"].numpy())
        if (self.scale.mean.shape != (FEATURE_COUNT,) or self.scale.std.shape != (FEATURE_COUNT,)
                or not np.isfinite(self.scale.mean).all() or not np.isfinite(self.scale.std).all()
                or (self.scale.std <= 0).any()):
            raise ValueError("Invalid feature scale in recognition checkpoint.")
        self.min_coverage = float(checkpoint["min_coverage"])
        if not 0 < self.min_coverage <= 1:
            raise ValueError("Recognition checkpoint must require positive measurement coverage.")
        self.confidence = float(checkpoint.get("confidence", 0.6))
        if not 0 <= self.confidence <= 1:
            raise ValueError("Invalid recognition checkpoint confidence threshold.")
        if self.kind == "logistic":
            self.weight, self.bias = checkpoint["weight"].numpy(), checkpoint["bias"].numpy()
            if self.weight.shape != (len(CLASSES), FEATURE_COUNT * 5) or self.bias.shape != (len(CLASSES),):
                raise ValueError("Invalid logistic regression checkpoint dimensions.")
            self.parameters = self.weight.size + self.bias.size
        else:
            self.model = build_model(self.kind, checkpoint["hidden"], checkpoint["dropout"])
            self.model.load_state_dict(checkpoint["state"])
            self.model.eval()
            self.parameters = sum(p.numel() for p in self.model.parameters())

    def probabilities(self, windows: Vector) -> Vector:
        if windows.ndim != 3 or windows.shape[1:] != (self.spec.frames, FEATURE_COUNT):
            raise ValueError("Recognition input does not match the checkpoint's window dimensions.")
        encoded = self.scale.encode(windows)
        if self.kind == "logistic":
            logits = aggregate(encoded) @ self.weight.T + self.bias
            exp = np.exp(logits - logits.max(axis=-1, keepdims=True))
            return exp / exp.sum(axis=-1, keepdims=True)
        with torch.inference_mode():
            return self.model(torch.from_numpy(encoded)).softmax(dim=-1).numpy()


def metadata(kind: str, spec: WindowSpec, scale: FeatureScale, min_coverage: float) -> dict:
    return {"kind": kind, "feature_version": FEATURE_VERSION, "classes": list(CLASSES),
            "window": asdict(spec), "mean": torch.from_numpy(scale.mean),
            "std": torch.from_numpy(scale.std), "min_coverage": min_coverage}


def load_predictor(path: Path, *, threads: int = 1) -> Predictor:
    torch.set_num_threads(threads)
    try:
        return Predictor(torch.load(path, map_location="cpu", weights_only=True))
    except (UnpicklingError, KeyError, TypeError, AttributeError, EOFError) as exc:
        raise ValueError(f"Invalid FitVision recognition checkpoint: {path}") from exc

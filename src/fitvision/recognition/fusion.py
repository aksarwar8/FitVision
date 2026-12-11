"""A matched-window ablation for pose and equipment modalities."""

from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch
from torch import nn
from sklearn.linear_model import LogisticRegression

from ..association import HandAssociation
from ..equipment import Detection
from ..equipment.sources import write_json
from .models import build_model
from .sequence import CLASSES, FEATURE_COUNT, FeatureScale, aggregate
from .training import classification_report

# Two observed class scores, then state, confidence, hip-relative XY and
# hip-relative velocity XY per wrist. NaN means unavailable.
HAND_FEATURES = 6
EQUIPMENT_FEATURES = 2 + 2 * HAND_FEATURES
FUSION_FEATURES = FEATURE_COUNT + EQUIPMENT_FEATURES
FUSION_VERSION = 1


class EquipmentFeatures:
    def __init__(self, max_gap_ms: int = 350):
        self._previous: dict[str, tuple[int, int, tuple[float, float]]] = {}
        self._max_gap_ms = max_gap_ms

    def row(self, timestamp_ms: int, detections: tuple[Detection, ...] | None,
            hands: tuple[HandAssociation, ...]) -> np.ndarray:
        values = np.full(EQUIPMENT_FEATURES, np.nan, dtype=np.float32)
        if detections is not None:
            values[:2] = 0
            for item in detections:
                values[item.class_id] = max(values[item.class_id], item.confidence)
        by_side = {hand.side: hand for hand in hands}
        for index, side in enumerate(("left", "right")):
            hand = by_side.get(side)
            if hand is None or hand.state == "unknown":
                continue
            offset = 2 + index * HAND_FEATURES
            values[offset] = float(hand.state == "held")
            if hand.state != "held" or not hand.observed:
                self._previous.pop(side, None)
                continue
            values[offset + 1] = hand.confidence
            if hand.relative_hip is None or hand.track_id is None:
                continue
            values[offset + 2:offset + 4] = hand.relative_hip
            previous = self._previous.get(side)
            if previous is not None and previous[1] == hand.track_id:
                dt = timestamp_ms - previous[0]
                if 0 < dt <= self._max_gap_ms:
                    values[offset + 4:offset + 6] = (np.asarray(hand.relative_hip) - previous[2]) * 1000 / dt
            self._previous[side] = timestamp_ms, hand.track_id, hand.relative_hip
        return values


class FusionGRU(nn.Module):
    """Project pose and equipment with separate encoders, then fuse causally."""

    def __init__(self, hidden: int = 32):
        super().__init__()
        self.pose = nn.Sequential(nn.Linear(FEATURE_COUNT * 2, hidden), nn.ReLU())
        self.equipment = nn.Sequential(nn.Linear(EQUIPMENT_FEATURES * 2, hidden), nn.ReLU())
        self.temporal = nn.GRU(hidden * 2, hidden, batch_first=True)
        self.output = nn.Linear(hidden, len(CLASSES))

    def forward(self, encoded: torch.Tensor) -> torch.Tensor:
        data, masks = encoded.chunk(2, dim=-1)
        pose = self.pose(torch.cat((data[..., :FEATURE_COUNT], masks[..., :FEATURE_COUNT]), dim=-1))
        equip_mask = masks[..., FEATURE_COUNT:]
        equipment = self.equipment(torch.cat((data[..., FEATURE_COUNT:], equip_mask), dim=-1))
        equipment = equipment * equip_mask.any(dim=-1, keepdim=True)
        _, hidden = self.temporal(torch.cat((pose, equipment), dim=-1))
        return self.output(hidden[-1])


def validate_paired(windows, labels, splits, subjects, sources) -> None:
    n = len(windows)
    if (windows.ndim != 3 or windows.shape[-1] != FUSION_FEATURES or windows.shape[1] < 2
            or any(np.shape(x) != (n,) for x in (labels, splits, subjects, sources))
            or not np.issubdtype(labels.dtype, np.integer) or np.isinf(windows).any()
            or np.any(labels < 0) or np.any(labels >= len(CLASSES))):
        raise ValueError("Invalid paired recognition archive.")
    if set(splits) != {"train", "val", "test"}:
        raise ValueError("Expected train, val and test windows.")
    for names in (subjects, sources):
        owners = {}
        for name, split in zip(names, splits, strict=True):
            if not str(name).strip() or owners.setdefault(name, split) != split:
                raise ValueError("Missing or overlapping subject/source group across paired splits.")
    # The same paired window IDs are used by every ablation branch.
    for split in ("train", "val", "test"):
        selected = splits == split
        if set(labels[selected]) != set(range(len(CLASSES))):
            raise ValueError(f"{split} must cover all exercise labels.")
        for values in (windows[selected, ..., :FEATURE_COUNT], windows[selected, ..., FEATURE_COUNT:]):
            if not np.isfinite(values).any():
                raise ValueError(f"{split} needs observations from both modalities.")


def _fit_network(net, x, y, train, val, epochs: int, seed: int):
    optimizer = torch.optim.AdamW(net.parameters(), lr=.002)
    generator = torch.Generator().manual_seed(seed)
    xt, yt = torch.from_numpy(x[train]), torch.from_numpy(y[train].astype(np.int64))
    xv = torch.from_numpy(x[val])
    counts = torch.bincount(yt, minlength=len(CLASSES))
    weights = len(yt) / (len(CLASSES) * counts.float())
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    best_metric, best_state, best_epoch = -1., None, None
    for epoch in range(1, epochs + 1):
        net.train()
        for batch in torch.randperm(len(xt), generator=generator).split(32):
            optimizer.zero_grad()
            loss_fn(net(xt[batch]), yt[batch]).backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5.)
            optimizer.step()
        net.eval()
        with torch.inference_mode():
            probabilities = net(xv).softmax(dim=-1).numpy()
        report = classification_report(y[val], probabilities, np.ones(val.sum()), 0., 0.)
        if report["forced_macro_f1"] > best_metric:
            best_metric = report["forced_macro_f1"]
            best_state = {name: value.detach().clone() for name, value in net.state_dict().items()}
            best_epoch = epoch
    net.load_state_dict(best_state)
    return net, best_epoch


def run_ablation(archive: Path, output: Path, *, epochs: int = 25, seed: int = 7,
                 confidence: float = .6, min_coverage: float = .30) -> dict:
    if epochs < 1 or not 0 <= confidence <= 1 or not 0 < min_coverage <= 1:
        raise ValueError("Invalid paired experiment settings.")
    with np.load(archive, allow_pickle=False) as data:
        x, y, splits, subjects, sources = (data[k] for k in ("windows", "labels", "splits", "subjects", "sources"))
    x = x.astype(np.float32)
    validate_paired(x, y, splits, subjects, sources)
    output.mkdir(parents=True, exist_ok=False)
    train, val, test = (splits == key for key in ("train", "val", "test"))
    branches = {
        "pose_logistic": ("logistic", x[..., :FEATURE_COUNT]),
        "pose_gru": ("gru", x[..., :FEATURE_COUNT]),
        "pose_cnn": ("cnn", x[..., :FEATURE_COUNT]),
        "equipment_logistic": ("logistic", x[..., FEATURE_COUNT:]),
        "combined_gru": ("fusion", x),
    }
    report = {}
    for name, (kind, values) in branches.items():
        torch.manual_seed(seed)
        scale = FeatureScale.fit(values[train])
        encoded = scale.encode(values)
        if kind == "logistic":
            net = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=seed)
            net.fit(aggregate(encoded[train]), y[train])

            def predict(batch):
                return net.predict_proba(aggregate(batch))

            best_epoch = None
            state = {"weight": torch.from_numpy(net.coef_), "bias": torch.from_numpy(net.intercept_)}
        else:
            net = FusionGRU() if kind == "fusion" else build_model(kind, 32, .15)
            net, best_epoch = _fit_network(net, encoded, y, train, val, epochs, seed)

            def predict(batch):
                with torch.inference_mode():
                    return net(torch.from_numpy(batch)).softmax(dim=-1).numpy()

            state = {"state": net.state_dict()}
        torch.save({
            "feature_version": FUSION_VERSION, "branch": name, "classes": list(CLASSES),
            "frames": x.shape[1], "confidence": confidence, "min_coverage": min_coverage,
            "mean": torch.from_numpy(scale.mean), "std": torch.from_numpy(scale.std), **state,
        }, output / f"{name}.pt")
        rows = {}
        for mask, split in ((val, "val"), (test, "test")):
            probabilities = predict(encoded[mask])
            coverage = np.isfinite(values[mask]).mean(axis=(1, 2))
            rows[split] = classification_report(y[mask], probabilities, coverage, confidence, min_coverage)
        windows = values[test]
        predict(encoded[test][:1])
        times = []
        for sample in windows[:100]:
            start = perf_counter_ns()
            predict(scale.encode(sample[None]))
            times.append((perf_counter_ns() - start) / 1e6)
        rows.update(best_epoch=best_epoch, latency_median_ms=float(np.median(times)),
                    latency_p95_ms=float(np.percentile(times, 95)))
        report[name] = rows
    combined = report["combined_gru"]["test"]
    baseline = report["pose_gru"]["test"]
    summary = {"models": report, "combined_minus_pose_gru_macro_f1": combined["macro_f1"] - baseline["macro_f1"],
               "splits": {key: int((splits == key).sum()) for key in ("train", "val", "test")},
               "seed": seed, "epochs": epochs, "confidence": confidence, "minimum_coverage": min_coverage,
               "torch_threads": torch.get_num_threads()}
    write_json(output / "metrics.json", summary)
    return summary

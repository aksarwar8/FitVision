"""Choose the deployed ONNX operating point exclusively on validation."""

from argparse import ArgumentParser
from pathlib import Path

from .dataset import dataset_rows, samples
from .detector import CLASSES, DetectionConfig, YoloXDetector, postprocess, preprocess
from .evaluation import evaluate
from .sources import file_digest, read_json, write_json

CONFIDENCES = (.02, .05, .10, .15, .25, .40, .60)
NMS_THRESHOLDS = (.30, .45, .60)


def class_counts(labels, predictions):
    """Use confidence-order, same-class matching at IoU .50."""
    totals = [[0, 0, 0] for _ in CLASSES]
    unmatched = set(range(len(labels)))
    for prediction in predictions:
        index, iou = max(
            ((i, labels[i][1].iou(prediction.box)) for i in sorted(unmatched)
             if labels[i][0] == prediction.class_id),
            key=lambda pair: pair[1], default=(None, 0.),
        )
        if iou >= .50:
            unmatched.remove(index)
            totals[prediction.class_id][0] += 1
        else:
            totals[prediction.class_id][1] += 1
    for i in unmatched:
        totals[labels[i][0]][2] += 1
    return totals


def calibrate(root: Path, model: Path, output: Path, *, size: int = 416,
              backend: str = "opencv", threads: int = 1) -> dict:
    detector = YoloXDetector(model, size, backend=backend, threads=threads)
    grid = {(confidence, nms): [[0, 0, 0] for _ in CLASSES]
            for confidence in CONFIDENCES for nms in NMS_THRESHOLDS}
    sessions = 0
    for sample in samples(root, dataset_rows(root), "val"):
        h, w = sample.image.shape[:2]
        tensor, ratio = preprocess(sample.image, size)
        raw = detector.forward(tensor)
        sessions += 1
        for nms in NMS_THRESHOLDS:
            predictions = postprocess(raw, w, h, ratio, DetectionConfig(min(CONFIDENCES), nms))
            for confidence in CONFIDENCES:
                operating = tuple(p for p in predictions if p.confidence >= confidence)
                for totals, counts in zip(grid[(confidence, nms)], class_counts(sample.labels, operating)):
                    for i, value in enumerate(counts):
                        totals[i] += value
    if any(counts[0] + counts[2] == 0 for counts in next(iter(grid.values()))):
        raise ValueError("Validation must include both equipment classes.")

    trials = []
    for (confidence, nms), counts in grid.items():
        score = [2 * tp / (2 * tp + fp + fn) if tp else 0. for tp, fp, fn in counts]
        trials.append({"confidence": confidence, "nms": nms, "macro_f1": sum(score) / len(score),
                       "tp": sum(x[0] for x in counts), "fp": sum(x[1] for x in counts),
                       "fn": sum(x[2] for x in counts),
                       "per_class_f1": dict(zip(CLASSES, score, strict=True))})
    best = max(trials, key=lambda row: (row["macro_f1"], -row["fp"], row["confidence"], -row["nms"]))
    record = {
        "split": "val", "validation_images": sessions,
        "manifest_sha256": file_digest(root / "manifest.json"), "model_sha256": file_digest(model),
        "input_size": size, "backend": backend, "threads": threads, "chosen": best, "trials": trials,
    }
    write_json(output, record)
    return record


def test_frozen(root: Path, model: Path, selection: Path, output: Path) -> dict:
    record = read_json(selection)
    if (record.get("split") != "val" or record.get("manifest_sha256") != file_digest(root / "manifest.json")
            or record.get("model_sha256") != file_digest(model)):
        raise ValueError("The validation selection does not match this frozen dataset and model.")
    chosen = record["chosen"]
    return evaluate(root, model, output, split="test", size=record["input_size"],
                    confidence=chosen["confidence"], nms=chosen["nms"], backend=record["backend"],
                    threads=record["threads"])


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--size", type=int, default=416)
    parser.add_argument("--backend", choices=("opencv", "ort"), default="opencv")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--test-with", type=Path)
    args = parser.parse_args()
    if args.test_with:
        result = test_frozen(args.data, args.model, args.test_with, args.output)
        print(result["operating_micro"])
    else:
        result = calibrate(args.data, args.model, args.output, size=args.size,
                           backend=args.backend, threads=args.threads)
        print(result["chosen"])


if __name__ == "__main__":
    main()

"""Held-out CPU evaluation for the deployed two-class detector."""

import platform
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from .dataset import Sample, dataset_rows, read_image, samples
from .detector import CLASSES, Detection, DetectionConfig, YoloXDetector, draw_box
from .sources import file_digest, write_json

BACKGROUND = len(CLASSES)


def match_errors(labels: tuple, predictions: tuple[Detection, ...], iou: float):
    """Greedily assign spatial matches by IoU, including wrong-class pairs."""
    edges = [(box.iou(pred.box), gi, pi)
             for gi, (_, box) in enumerate(labels) for pi, pred in enumerate(predictions)]
    used_gt, used_pred, pairs = set(), set(), []
    for overlap, gi, pi in sorted(edges, key=lambda edge: (-edge[0], edge[2], edge[1])):
        if overlap < iou:
            break
        if gi not in used_gt and pi not in used_pred:
            used_gt.add(gi)
            used_pred.add(pi)
            pairs.append((gi, pi))
    return (pairs, sorted(set(range(len(labels))) - used_gt),
            sorted(set(range(len(predictions))) - used_pred))


def coco_ap(images: list, annotations: list, predictions: list, *, object_sizes: bool = False) -> dict:
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    categories = [{"id": i, "name": label} for i, label in enumerate(CLASSES)]
    data = {"images": images, "categories": categories, "info": {}}
    with redirect_stdout(StringIO()):
        ground_truth = COCO()
        ground_truth.dataset = {**data, "annotations": annotations}
        ground_truth.createIndex()
        if predictions:
            detected = ground_truth.loadRes(predictions)
        else:
            detected = COCO()
            detected.dataset = {**data, "annotations": []}
            detected.createIndex()
        evaluator = COCOeval(ground_truth, detected, "bbox")
        evaluator.evaluate()
        evaluator.accumulate()
    precision = evaluator.eval["precision"][:, :, :, 0, -1]

    def average(values):
        present = values[values >= 0]
        return float(present.mean()) if present.size else None

    result = {"map50": average(precision[0]), "map50_95": average(precision),
            "per_class": {label: {"ap50": average(precision[0, :, i]),
                                  "ap50_95": average(precision[:, :, i])}
                          for i, label in enumerate(CLASSES)}}
    if object_sizes:
        result["ap_by_size"] = {
            area: {"ap50": average(evaluator.eval["precision"][0, :, :, index, -1]),
                   "ap50_95": average(evaluator.eval["precision"][:, :, :, index, -1]),
                   "per_class_ap50_95": {
                       label: average(evaluator.eval["precision"][:, :, i, index, -1])
                       for i, label in enumerate(CLASSES)}}
            for index, area in enumerate(evaluator.params.areaRngLbl) if index
        }
    return result


def _failure_image(sample: Sample, predictions: tuple[Detection, ...], missed: set[int],
                   false: set[int], output: Path) -> None:
    canvas = sample.image.copy()
    for i, (cls, box) in enumerate(sample.labels):
        draw_box(canvas, box, f"{'MISS' if i in missed else 'GT'} {CLASSES[cls]}", (60, 210, 90))
    for i, pred in enumerate(predictions):
        draw_box(canvas, pred.box, f"{'FP' if i in false else 'PRED'} {pred.label} {pred.confidence:.2f}",
                 (30, 70, 235) if i in false else (230, 170, 60))
    if not cv2.imwrite(str(output / sample.path.name), canvas):
        raise OSError(f"Could not save failure preview {sample.path.name}")


def evaluate(root: Path, model: Path, output: Path, *, size: int, confidence: float,
             nms: float, score_floor: float = 0.001, warmup: int = 5,
             previews: int = 50, split: str = "test", backend: str = "opencv", threads: int = 1,
             object_sizes: bool = False) -> dict:
    if not 0 <= score_floor <= confidence <= 1 or warmup < 0 or previews < 0:
        raise ValueError("Invalid evaluation thresholds or counts.")
    rows = dataset_rows(root)
    if split not in ("val", "test"):
        raise ValueError("Evaluate only the validation or test split.")
    paths = [root / "images" / split / row["name"] for row in rows if row["split"] == split]
    if not paths:
        raise ValueError(f"The {split} split is empty.")
    detector = YoloXDetector(model, size, DetectionConfig(score_floor, nms),
                             backend=backend, threads=threads)
    if warmup:
        image = read_image(paths[0])
        for _ in range(warmup):
            detector.detect(image)

    output.mkdir(parents=True, exist_ok=False)
    failures = output / "failures"
    failures.mkdir()
    matrix = np.zeros((BACKGROUND + 1, BACKGROUND + 1), dtype=int)
    true_positives = np.zeros(BACKGROUND, dtype=int)
    false_positives = np.zeros(BACKGROUND, dtype=int)
    false_negatives = np.zeros(BACKGROUND, dtype=int)
    images, annotations, predictions, errors, latency = [], [], [], [], []
    for image_id, sample in enumerate(samples(root, rows, split), start=1):
        h, w = sample.image.shape[:2]
        images.append({"id": image_id, "width": w, "height": h})
        for cls, box in sample.labels:
            x, y, bw, bh = box.xywh
            annotations.append({"id": len(annotations) + 1, "image_id": image_id,
                                "category_id": cls, "bbox": [x, y, bw, bh],
                                "area": bw * bh, "iscrowd": 0})
        start = perf_counter()
        detections = detector.detect(sample.image)
        latency.append(perf_counter() - start)
        for pred in detections:
            predictions.append({"image_id": image_id, "category_id": pred.class_id,
                                "bbox": list(pred.box.xywh), "score": pred.confidence})
        operating = tuple(pred for pred in detections if pred.confidence >= confidence)
        pairs, missed, false = match_errors(sample.labels, operating, .50)
        for gi, pi in pairs:
            gt_cls, pred_cls = sample.labels[gi][0], operating[pi].class_id
            matrix[gt_cls, pred_cls] += 1
        for gi in missed:
            matrix[sample.labels[gi][0], BACKGROUND] += 1
        for pi in false:
            matrix[BACKGROUND, operating[pi].class_id] += 1

        # Precision and recall match independently within each class in score order.
        class_missed, class_false = set(), set()
        for cls in range(BACKGROUND):
            gt = [i for i, (label, _) in enumerate(sample.labels) if label == cls]
            pred = [i for i, item in enumerate(operating) if item.class_id == cls]
            unmatched = set(gt)
            for pi in pred:
                candidates = [(sample.labels[gi][1].iou(operating[pi].box), -gi) for gi in unmatched]
                overlap, neg_index = max(candidates, default=(0.0, 0))
                if overlap >= .50:
                    unmatched.remove(-neg_index)
                    true_positives[cls] += 1
                else:
                    class_false.add(pi)
                    false_positives[cls] += 1
            class_missed.update(unmatched)
            false_negatives[cls] += len(unmatched)
        if class_missed or class_false:
            errors.append({
                "image": sample.path.name,
                "false_positives": [{"class": operating[i].label, "confidence": operating[i].confidence,
                                     "xyxy": operating[i].box.xyxy} for i in sorted(class_false)],
                "misses": [{"class": CLASSES[sample.labels[i][0]], "xyxy": sample.labels[i][1].xyxy}
                           for i in sorted(class_missed)],
            })
            if len(errors) <= previews:
                _failure_image(sample, operating, class_missed, class_false, failures)
    if {ann["category_id"] for ann in annotations} != set(range(BACKGROUND)):
        raise ValueError(f"The {split} split must contain ground truth for both classes.")

    # Time an independent read-and-detect pass at the deployment threshold.
    detector.config = DetectionConfig(confidence, nms)
    start = perf_counter()
    for path in paths:
        detector.detect(read_image(path))
    elapsed = perf_counter() - start
    ap = coco_ap(images, annotations, predictions, object_sizes=object_sizes)

    def operating_metrics(tp, fp, fn):
        return {"tp": int(tp), "fp": int(fp), "fn": int(fn),
                "precision": float(tp / (tp + fp)) if tp + fp else None,
                "recall": float(tp / (tp + fn)) if tp + fn else None}

    report = {
        **ap, "images": len(images), "boxes": len(annotations),
        "operating_micro": operating_metrics(true_positives.sum(), false_positives.sum(), false_negatives.sum()),
        "operating_per_class": {
            label: operating_metrics(true_positives[i], false_positives[i], false_negatives[i])
            for i, label in enumerate(CLASSES)
        },
        "confusion": {"labels": (*CLASSES, "background"), "rows": "ground truth",
                      "columns": "prediction", "matrix": matrix.tolist()},
        "thresholds": {"confidence": confidence, "nms_iou": nms, "ap_score_floor": score_floor,
                       "match_iou": .50, "coco_max_detections": 100},
        "cpu": {"processor": platform.processor(), "platform": platform.platform(),
                "backend": backend, "onnx_runtime_threads": threads if backend == "ort" else None,
                "opencv": cv2.__version__, "opencv_threads": cv2.getNumThreads(), "warmup": warmup,
                "ap_detect_median_ms": float(np.median(latency) * 1000),
                "ap_detect_p95_ms": float(np.percentile(latency, 95) * 1000),
                "image_read_and_detect_fps": len(images) / elapsed},
        "manifest_sha256": file_digest(root / "manifest.json"), "model_sha256": file_digest(model),
        "input_size": size, "split": split, "failure_images": len(errors),
    }
    write_json(output / "metrics.json", report)
    write_json(output / "errors.json", errors)
    return report

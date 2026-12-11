"""Evaluate trained detector tracks against sparse real identity annotations."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean
from time import perf_counter

from fitvision.equipment import CLASSES, Box, DetectionConfig, YoloXDetector
from fitvision.equipment.sources import file_digest, read_json, write_json
from fitvision.tracking import TrackConfig
from fitvision.video import OpenCVSource

from evaluation.tracking import score


def sparse_truth(item: dict, image_width: int, image_height: int, review_width: int, review_height: int):
    # The reviewed inventory keeps each stable identity at the same box index.
    sx, sy = image_width / review_width, image_height / review_height
    return {row["frame"]: [(i + 1, CLASSES.index(name), Box(x1 * sx, y1 * sy, x2 * sx, y2 * sy))
                           for i, (name, x1, y1, x2, y2) in enumerate(row["boxes"])]
            for row in item["frames"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inventory", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("detector_selection", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tracker-selection", type=Path)
    args = parser.parse_args()
    doc = read_json(args.inventory)
    detector_selection = read_json(args.detector_selection)
    model_sha = file_digest(args.model)
    if detector_selection["model_sha256"] != model_sha or detector_selection["split"] != "val":
        raise ValueError("Tracker evaluation requires the trained model and frozen detector validation settings.")
    inventory_sha = file_digest(args.inventory)
    chosen = detector_selection["chosen"]
    split = "test" if args.tracker_selection else "val"
    review_rows = [item for item in doc["sources"] if item["split"] == split and item.get("tracking_reviewed")]
    if not review_rows:
        raise ValueError("No independently reviewed track identities are available.")
    methods = [(mode, interval) for mode in ("greedy", "kalman", "byte") for interval in (1, 2, 3)]
    if args.tracker_selection:
        selected = read_json(args.tracker_selection)
        if (selected["split"] != "val" or selected["model_sha256"] != model_sha
                or selected["inventory_sha256"] != inventory_sha
                or selected["detector_selection_sha256"] != file_digest(args.detector_selection)):
            raise ValueError("Tracker selection does not match the frozen test protocol.")
        methods = [(mode, selected["chosen"]["interval"]) for mode in ("greedy", "kalman", "byte")]
    low = min(.10, chosen["confidence"] / 2)
    detector = YoloXDetector(args.model, detector_selection["input_size"],
                             DetectionConfig(low, chosen["nms"]), backend=detector_selection["backend"],
                             threads=detector_selection["threads"])
    outputs = defaultdict(list)
    for item in review_rows:
        path = Path(item["path"])
        if file_digest(path) != item["sha256"]:
            raise ValueError(f"Reference media changed: {path}")
        frames, decode_detect = [], []
        start = perf_counter()
        with OpenCVSource(path) as source:
            reference = None
            first = min(row["frame"] for row in item["frames"])
            last = max(row["frame"] for row in item["frames"])
            for frame in source.frames():
                decoded = perf_counter()
                if frame.index < first:
                    start = perf_counter()
                    continue
                if frame.index > last:
                    break
                if reference is None:
                    h, w = frame.bgr.shape[:2]
                    reference = sparse_truth(item, w, h, doc["review_width"], doc["review_height"])
                detections = detector.detect(frame.bgr)
                end = perf_counter()
                decode_detect.append((decoded - start, end - decoded))
                frames.append((frame.timestamp_ms, reference.get(frame.index), detections))
                start = perf_counter()
        if len(frames) != last - first + 1:
            raise ValueError(f"Reference interval could not be completely decoded: {path}")
        for mode, interval in methods:
            result = score(frames, TrackConfig(mode=mode, high_score=chosen["confidence"], low_score=low,
                                               detection_interval=interval))
            decode_seconds = sum(x[0] for x in decode_detect)
            detect_seconds = sum(x[1] for x in decode_detect[::interval])
            tracking_seconds = len(frames) / result["tracking_update_fps"]
            outputs[(mode, interval)].append({
                "source": item["source_id"], **result,
                "serial_fps_estimate": len(frames) / (decode_seconds + detect_seconds + tracking_seconds),
            })
    runs = [{"mode": mode, "interval": interval, "sequences": values,
             **{metric: mean(row[metric] for row in values) for metric in (
                 "mota", "idf1", "hota", "serial_fps_estimate"
             )},
             "identity_switches": sum(row["identity_switches"] for row in values),
             "fragmentations": sum(row["fragmentations"] for row in values)}
            for (mode, interval), values in outputs.items()]
    result = {
        "evidence": "trained detector, sparse manual identity references",
        "timing": "measured serial stages replayed from shared detections, excludes rendering and pose",
        "aggregation": "macro mean over sequences for rate metrics",
        "split": split, "inventory_sha256": inventory_sha, "model_sha256": model_sha,
        "detector_selection_sha256": file_digest(args.detector_selection), "runs": runs,
    }
    if split == "val":
        result["chosen"] = max(runs, key=lambda row: (row["hota"], row["idf1"], -row["interval"]))
    write_json(args.output, result)


if __name__ == "__main__":
    main()

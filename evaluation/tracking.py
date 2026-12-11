"""Compare trackers on a fixed detection stream with TrackEval."""

import argparse
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from fitvision.equipment import Box, Detection
from fitvision.equipment.sources import file_digest, write_json
from fitvision.tracking import EquipmentTracker, TrackConfig


def controlled_sequence():
    """Two crossing dumbbells, a barbell and low-score/absent observations."""
    rng = np.random.default_rng(17)
    for i in range(48):
        time = 70 * i + (i % 3) * 10
        truth = [
            (1, 0, Box(20 + 3 * i, 65, 46 + 3 * i, 91)),
            (2, 0, Box(180 - 3 * i, 72, 206 - 3 * i, 98)),
            (3, 1, Box(54, 125 + i, 132, 139 + i)),
        ]
        detections = []
        for identity, cls, box in truth:
            if identity == 1 and 26 <= i <= 28:
                continue
            dx, dy = rng.normal(0, 0.8, 2)
            confidence = .23 if identity == 1 and 15 <= i <= 22 else .9
            detected = Box(box.x1 + dx, box.y1 + dy, box.x2 + dx, box.y2 + dy)
            detections.append(Detection(detected, cls, confidence))
        if i % 11 == 0:
            detections.append(Detection(Box(8, 8, 30, 30), 0, .55))
        rng.shuffle(detections)
        yield time, truth, tuple(detections)


def load_sequence(path: Path):
    document = json.loads(path.read_text(encoding="utf-8-sig"))
    for key in ("provenance", "license", "group", "split"):
        if not document[key].strip():
            raise ValueError(f"Missing tracking sequence {key}.")
    if document["split"] not in ("val", "test"):
        raise ValueError("Scoring requires a validation or independent test sequence.")
    for row in document["frames"]:
        truth = [(item["id"], item["class_id"], Box(*item["xyxy"])) for item in row["ground_truth"]]
        if len({item[0] for item in truth}) != len(truth):
            raise ValueError("Track identities must be unique within a frame.")
        for _, cls, box in truth:
            Detection(box, cls, 1.)
        predictions = tuple(Detection(Box(*item["xyxy"]), item["class_id"], item["confidence"])
                            for item in row["detections"])
        yield row["timestamp_ms"], truth, predictions


def score(frames, config: TrackConfig) -> dict:
    from trackeval.metrics import CLEAR, HOTA, Identity

    tracker = EquipmentTracker(config)
    gt_ids, tracked_ids, overlaps, timing = [], [], [], []
    for index, (timestamp_ms, truth, detections) in enumerate(frames):
        observations = detections if tracker.needs_detection(index) else None
        start = perf_counter_ns()
        tracks = tracker.update(timestamp_ms, observations)
        timing.append((perf_counter_ns() - start) / 1e6)
        if truth is None:
            continue
        visible = [t for t in tracks if t.state == "confirmed"]
        gt_ids.append(np.array([identity for identity, _, _ in truth], dtype=int))
        tracked_ids.append(np.array([t.id for t in visible], dtype=int))
        overlap = np.zeros((len(truth), len(visible)))
        for i, (_, cls, box) in enumerate(truth):
            for j, t in enumerate(visible):
                if cls == t.class_id:
                    overlap[i, j] = box.iou(t.point.box)
        overlaps.append(overlap)
    if not timing or not sum(map(len, gt_ids)):
        raise ValueError("At least one frame with equipment ground truth is required.")

    def consecutive_ids(rows):
        lookup = {key: i for i, key in enumerate(sorted({int(key) for row in rows for key in row}))}
        return [np.array([lookup[key] for key in row], dtype=int) for row in rows], len(lookup)

    remapped_gt, gt_count = consecutive_ids(gt_ids)
    remapped_pred, pred_count = consecutive_ids(tracked_ids)
    data = {
        "num_timesteps": len(gt_ids), "gt_ids": remapped_gt, "tracker_ids": remapped_pred,
        "similarity_scores": overlaps, "num_gt_ids": gt_count, "num_tracker_ids": pred_count,
        "num_gt_dets": sum(map(len, gt_ids)), "num_tracker_dets": sum(map(len, tracked_ids)),
    }
    settings = {"THRESHOLD": .5, "PRINT_CONFIG": False}
    clear = CLEAR(settings).eval_sequence(data)
    identity = Identity(settings).eval_sequence(data)
    hota = HOTA().eval_sequence(data)
    return {
        "frames": len(gt_ids), "processed_frames": len(timing), "mota": float(clear["MOTA"]), "idf1": float(identity["IDF1"]),
        "hota": float(np.mean(hota["HOTA"])), "identity_switches": int(clear["IDSW"]),
        "fragmentations": int(clear["Frag"]), "false_positives": int(clear["CLR_FP"]),
        "misses": int(clear["CLR_FN"]), "median_update_ms": float(np.median(timing)),
        "p95_update_ms": float(np.percentile(timing, 95)), "tracking_update_fps": len(timing) * 1000 / sum(timing),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--sequence", type=Path)
    parser.add_argument("--interval", type=int, default=1)
    args = parser.parse_args()
    synthetic = args.sequence is None
    frames = list(controlled_sequence() if synthetic else load_sequence(args.sequence))
    report = {
        "evidence": "synthetic" if synthetic else "annotated_sequence",
        "input_sha256": None if synthetic else file_digest(args.sequence),
        "detection_interval": args.interval,
        "results": {mode: score(frames, TrackConfig(mode=mode, detection_interval=args.interval))
                    for mode in ("greedy", "kalman", "byte")},
    }
    write_json(args.output, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

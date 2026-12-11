"""Score a fresh sparse, manually boxed multi-person exercise sequence."""
import argparse
from pathlib import Path

import cv2
import numpy as np

from evaluation.tracking import score
from fitvision.equipment.sources import file_digest, read_json, write_json
from fitvision.tracking import TrackConfig, assign


def reference_coverage(frames):
    total = matched = 0
    for _, truth, detections in frames:
        if truth is None:
            continue
        total += len(truth)
        weights = np.array([[box.iou(pred.box) for pred in detections] for _, _, box in truth])
        matched += len(assign(weights, .5))
    return {"matched_reference_people": matched, "reference_people": total,
            "coverage": matched / total if total else None}


def main():
    from evaluation.phase9_people import collect

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--pose", type=Path, default=Path("models/pose_landmarker_lite.task"))
    args = parser.parse_args()
    ref = read_json(args.reference)
    cv2.setNumThreads(2)
    configs = {name: TrackConfig(mode=mode, high_score=.50, low_score=.25)
               for name, mode in (("greedy", "greedy"), ("sort-style", "kalman"), ("bytetrack-style", "byte"))}
    arms = {}
    for proposal in ("mediapipe", "crop-recovery", "hog"):
        frames, runtime = collect(ref, args.pose, proposal)
        arms[proposal] = {"runtime": runtime, "raw_proposals": reference_coverage(frames),
                          "trackers": {name: score(frames, cfg) for name, cfg in configs.items()}}
    write_json(args.output, {"reference_sha256": file_digest(args.reference),
                            "groups": 1, "annotated_frames": len(ref["frames"]), "arms": arms,
                            "promotion_eligible": False, "scope": "Sparse manual visible person boxes, one clip"})


if __name__ == "__main__":
    main()

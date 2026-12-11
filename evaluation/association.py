"""Measure association against a sparse hand-labeled diagnostic with supplied boxes."""

import argparse
from pathlib import Path

from fitvision.association import AssociationConfig, HANDS, WristAssociator, cropped_body_scale, pose_pixels
from fitvision.equipment import Box
from fitvision.equipment.sources import file_digest, read_json, write_json
from fitvision.pose import MediaPipePoseEstimator, PoseConfig
from fitvision.tracking import Track, TrackPoint
from fitvision.video import OpenCVSource


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("annotations", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--pose", default=Path("models/pose_landmarker_lite.task"), type=Path)
    parser.add_argument("--cropped-scale", action="store_true")
    args = parser.parse_args()
    reference = read_json(args.annotations)
    if file_digest(args.video) != reference["video_sha256"]:
        raise ValueError("Reference annotation hash does not match the diagnostic clip.")
    labels = {row["index"]: row for row in reference["frames"]}
    if not labels or len(labels) != len(reference["frames"]):
        raise ValueError("The reference requires unique annotated video frame indices.")
    associator = WristAssociator(AssociationConfig(cropped_scale=args.cropped_scale))
    predictions = []
    with (OpenCVSource(args.video) as source,
          MediaPipePoseEstimator(PoseConfig(args.pose)) as estimator):
        for frame in source.frames():
            if frame.index > max(labels):
                break
            pose = estimator.estimate(frame)
            row = labels.get(frame.index)
            if row is None:
                continue
            h, w = frame.bgr.shape[:2]
            sx, sy = w / reference["annotation_width"], h / reference["annotation_height"]
            # Supply the annotated identity and box to isolate the association stage.
            tracks = []
            for item in row.get("objects", [{"id": 1, "class_id": 1, "xyxy": row.get("xyxy")}]):
                x1, y1, x2, y2 = item["xyxy"]
                point = TrackPoint(frame.timestamp_ms, Box(x1 * sx, y1 * sy, x2 * sx, y2 * sy), True)
                tracks.append(Track(item["id"], item["class_id"], 1.0, "confirmed", point, (point,)))
            points, scale = pose_pixels(pose, w, h, associator.config.min_landmark)
            fallback_points, _ = pose_pixels(pose, w, h, max(.70, associator.config.min_landmark))
            for hand in associator.update(frame.timestamp_ms, pose, tuple(tracks), w, h):
                expected = row[hand.side]
                if expected not in ("held", "released", "unknown"):
                    raise ValueError(f"Invalid hand label: {expected}")
                expected_id = row.get(hand.side + "_track_id", 1) if expected == "held" else None
                predictions.append({"index": frame.index, "side": hand.side, "expected": expected,
                                    "expected_track_id": expected_id, "torso_visible": scale is not None,
                                    "wrist_visible": HANDS[hand.side] in points,
                                    "fallback_geometry": cropped_body_scale(fallback_points, HANDS[hand.side]) is not None,
                                    "scale_source": hand.scale_source,
                                    "predicted": hand.state, "track_id": hand.track_id,
                                    "confidence": hand.confidence,
                                    "correct": hand.state == expected and
                                    (expected != "held" or hand.track_id == expected_id)})
    if len(predictions) != len(labels) * 2:
        raise ValueError("The decoder did not yield every annotated frame.")
    accepted = [row for row in predictions if row["predicted"] != "unknown"]
    report = {"evidence": "real_sparse_annotation_with_oracle_equipment_boxes",
              "annotation_sha256": file_digest(args.annotations), "video_sha256": reference["video_sha256"],
              "frames": len(labels), "hands": len(predictions),
              "exact_state_accuracy": sum(row["correct"] for row in predictions) / len(predictions),
              "coverage": len(accepted) / len(predictions),
              "accuracy_when_accepted": sum(row["correct"] for row in accepted) / len(accepted) if accepted else None,
              "cropped_scale_enabled": args.cropped_scale,
              "unknown_rate": sum(row["predicted"] == "unknown" for row in predictions) / len(predictions),
              "predictions": predictions}
    write_json(args.output, report)
    print(f"{report['frames']} frames, {report['hands']} hands, accuracy {report['exact_state_accuracy']:.3f}")


if __name__ == "__main__":
    main()

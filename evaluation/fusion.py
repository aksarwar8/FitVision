"""Prepare or train a group-disjoint paired recognition ablation."""

import argparse
from pathlib import Path

import numpy as np
import torch

from fitvision.association import WristAssociator
from fitvision.equipment import DetectionConfig, YoloXDetector
from fitvision.equipment.sources import file_digest, write_json
from fitvision.features import FeatureExtractor
from fitvision.pose import MediaPipePoseEstimator, PoseConfig
from fitvision.recognition.dataset import read_manifest
from fitvision.recognition.fusion import FUSION_FEATURES, EquipmentFeatures, run_ablation, validate_paired
from fitvision.recognition.sequence import CLASSES, CausalWindows, WindowSpec, frame_vector
from fitvision.tracking import EquipmentTracker, TrackConfig
from fitvision.video import OpenCVSource


def prepare(args):
    segments = read_manifest(args.manifest)
    if any(not row.subject_id for row in segments):
        raise ValueError("Paired inputs require subject IDs on all segments.")
    track_config = TrackConfig(detection_interval=args.interval)
    detector = YoloXDetector(args.model, args.size, DetectionConfig(confidence=track_config.low_score))
    windows, labels, splits, subjects, sources = [], [], [], [], []
    for segment in segments:
        extract, equipment = FeatureExtractor(), EquipmentFeatures()
        tracker, associate = EquipmentTracker(track_config), WristAssociator()
        buffer = CausalWindows(WindowSpec(), FUSION_FEATURES)
        with (OpenCVSource(segment.video) as source,
              MediaPipePoseEstimator(PoseConfig(args.pose)) as pose_estimator):
            for frame in source.frames():
                timestamp = frame.timestamp_ms
                if timestamp < segment.start_ms:
                    continue
                if segment.end_ms is not None and timestamp >= segment.end_ms:
                    break
                h, w = frame.bgr.shape[:2]
                pose = pose_estimator.estimate(frame)
                feats = extract.extract(frame.index, timestamp, pose.landmarks, w, h)
                observations = detector.detect(frame.bgr) if tracker.needs_detection(frame.index) else None
                tracks = tracker.update(timestamp, observations)
                hands = associate.update(timestamp, pose, tracks, w, h)
                row = np.concatenate((frame_vector(feats, pose.landmarks, w, h),
                                      equipment.row(timestamp, observations, hands)))
                for window in buffer.push(timestamp, row):
                    windows.append(window.values)
                    labels.append(CLASSES.index(segment.label))
                    splits.append(segment.split)
                    subjects.append(segment.subject_id)
                    sources.append(segment.source_id)
    args.output.mkdir(parents=True, exist_ok=False)
    arrays = {key: np.array(values) for key, values in zip(
        ("windows", "labels", "splits", "subjects", "sources"),
        (windows, labels, splits, subjects, sources),
    )}
    validate_paired(*arrays.values())
    np.savez_compressed(args.output / "paired.npz", **arrays)
    write_json(args.output / "provenance.json", {
        "manifest_sha256": file_digest(args.manifest), "equipment_sha256": file_digest(args.model),
        "pose_sha256": file_digest(args.pose), "detection_interval": args.interval,
        "input_size": args.size, "segments": len(segments),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("manifest", type=Path)
    prep.add_argument("model", type=Path)
    prep.add_argument("output", type=Path)
    prep.add_argument("--pose", type=Path, default=Path("models/pose_landmarker_lite.task"))
    prep.add_argument("--interval", type=int, default=1)
    prep.add_argument("--size", type=int, default=416)
    train = sub.add_parser("train")
    train.add_argument("archive", type=Path)
    train.add_argument("output", type=Path)
    train.add_argument("--epochs", type=int, default=25)
    train.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args)
    else:
        torch.set_num_threads(args.threads)
        run_ablation(args.archive, args.output, epochs=args.epochs)


if __name__ == "__main__":
    main()

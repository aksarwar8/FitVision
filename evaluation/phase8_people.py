"""Compare the anonymous person tracker against sparse real boxes and a controlled crossing."""

import argparse
from pathlib import Path
from time import perf_counter, perf_counter_ns

import cv2
import numpy as np
import psutil

from evaluation.tracking import controlled_sequence, score
from fitvision.equipment import Box, Detection
from fitvision.equipment.sources import file_digest, read_json, write_json
from fitvision.multi_pose import MediaPipeMultiPoseEstimator, MultiPersonAnalysis, person_geometry
from fitvision.pose import PoseConfig
from fitvision.tracking import TrackConfig
from fitvision.video import OpenCVSource


def fetch_reference(reference, output):
    if output.exists():
        if file_digest(output) != reference["sha256"]:
            raise ValueError("Existing reference video does not match its digest.")
        return
    cap = cv2.VideoCapture(reference["download"], cv2.CAP_FFMPEG,
                           [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 18000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 18000])
    size = reference["output_width"], reference["output_height"]
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".partial.avi")
    writer = None
    try:
        if not cap.isOpened() or not cap.set(cv2.CAP_PROP_POS_FRAMES, reference["source_first_frame"]):
            raise OSError("Could not seek to the DVIDS reference frames.")
        if cap.get(cv2.CAP_PROP_FPS) != reference["source_fps"]:
            raise ValueError("DVIDS source frame rate changed.")
        writer = cv2.VideoWriter(str(temporary), cv2.VideoWriter_fourcc(*"MJPG"), float(reference["source_fps"]), size)
        if not writer.isOpened():
            raise OSError("Could not create DVIDS reference clip.")
        for _ in range(reference["source_frame_count"]):
            ok, frame = cap.read()
            if not ok:
                raise OSError("DVIDS source ended before the reference interval.")
            writer.write(cv2.resize(frame, size))
    finally:
        cap.release()
        if writer is not None:
            writer.release()
    if file_digest(temporary) != reference["sha256"]:
        raise ValueError("DVIDS excerpt hash differs from reviewed media.")
    temporary.replace(output)


def reclassify_fixture():
    for time, truth, detections in controlled_sequence():
        yield time, [(i, 0, box) for i, _, box in truth], tuple(
            Detection(item.box, 0, item.confidence) for item in detections)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--pose", type=Path, default=Path("models/pose_landmarker_lite.task"))
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(2)
    doc = read_json(args.reference)
    path = Path(doc["path"])
    if args.fetch:
        fetch_reference(doc, path)
    if file_digest(path) != doc["sha256"]:
        raise ValueError("Real boxes require the reviewed media.")
    labels = {row["index"]: row["boxes"] for row in doc["frames"]}
    if doc["split"] != "test" or len(labels) != len(doc["frames"]):
        raise ValueError("Expected independent, unique, sparse frame references.")

    frames = []
    inference, analysis_ms = [], []
    proc = psutil.Process()
    rss = start_rss = proc.memory_info().rss
    people = MultiPersonAnalysis("squat")
    start = perf_counter()
    with MediaPipeMultiPoseEstimator(PoseConfig(args.pose)) as estimator, OpenCVSource(path) as source:
        initialization = (perf_counter() - start) * 1000
        loop = perf_counter()
        for frame in source.frames():
            h, w = frame.bgr.shape[:2]
            sx, sy = w / doc["annotation_width"], h / doc["annotation_height"]
            poses, elapsed = estimator.estimate_people(frame)
            detections = [geom for pose in poses if (geom := person_geometry(pose, w, h)) is not None]
            annotated = labels.get(frame.index)
            truth = None if annotated is None else [
                (i, 0, Box(x1 * sx, y1 * sy, x2 * sx, y2 * sy)) for i, x1, y1, x2, y2 in annotated]
            frames.append((frame.timestamp_ms, truth, tuple(Detection(box, 0, confidence) for box, confidence in detections)))
            now = perf_counter_ns()
            people.update(frame, poses)
            analysis_ms.append((perf_counter_ns() - now) / 1e6)
            inference.append(elapsed / 1e6)
            rss = max(rss, proc.memory_info().rss)
        end = perf_counter()
    fixture = list(reclassify_fixture())
    variants = {name: TrackConfig(mode=name, high_score=.50, low_score=.25)
                for name in ("greedy", "kalman", "byte")}
    report = {
        "reference_sha256": file_digest(args.reference), "media_sha256": doc["sha256"],
        "real": {name: score(frames, cfg) for name, cfg in variants.items()},
        "controlled_synthetic": {name: score(fixture, cfg) for name, cfg in variants.items()},
        "pipeline": {"native_frames": len(frames), "labeled_frames": len(labels), "initialization_ms": initialization,
                     "decode_pose_tracking_analysis_fps": len(frames) / (end - loop),
                     "inference_p50_ms": float(np.median(inference)), "inference_p95_ms": float(np.percentile(inference, 95)),
                     "person_analysis_p50_ms": float(np.median(analysis_ms)),
                     "person_analysis_p95_ms": float(np.percentile(analysis_ms, 95)),
                     "peak_rss_mib": rss / 1024**2, "rss_increase_mib": (rss - start_rss) / 1024**2,
                     "anonymous_tracks": {i: {"observed_frames": row["observed_frames"], "reps": row["repetitions"]}
                                          for i, row in people.report().items()}},
    }
    write_json(args.output, report)


if __name__ == "__main__":
    main()

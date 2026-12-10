"""Manifest validation and reusable video-to-window preparation."""

import csv
import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from ..features import FeatureExtractor
from ..pose import MediaPipePoseEstimator, PoseConfig
from ..video import OpenCVSource, VideoFrame
from .sequence import CLASSES, FEATURE_COUNT, FEATURE_VERSION, CausalWindows, WindowSpec, frame_vector

SPLITS = ("train", "val", "test")


@dataclass(frozen=True, slots=True)
class Segment:
    video: Path
    source_id: str
    subject_id: str
    split: str
    label: str
    view: str
    license: str
    start_ms: int = 0
    end_ms: int | None = None
    manifest_record: int | None = None


def read_manifest(path: Path, *, check_content: bool = True) -> list[Segment]:
    segments = []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"video", "source_id", "subject_id", "split", "label", "view", "license"}
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError(f"Manifest requires columns {', '.join(sorted(required))}.")
        for line, row in enumerate(reader, start=2):
            if not all(row.get(key) and row[key].strip() for key in required - {"subject_id"}):
                raise ValueError(f"Missing required manifest value on line {line}.")
            segment = Segment(
                video=(path.parent / row["video"].strip()).resolve(),
                source_id=row["source_id"].strip(), subject_id=(row["subject_id"] or "").strip(),
                split=row["split"].strip(), label=row["label"].strip(), view=row["view"].strip(),
                license=row["license"].strip(), start_ms=int(row.get("start_ms") or 0),
                end_ms=int(row["end_ms"]) if row.get("end_ms") else None,
                manifest_record=line - 1,
            )
            if segment.split not in SPLITS or segment.label not in CLASSES:
                raise ValueError(f"Invalid split or exercise label on line {line}.")
            if segment.start_ms < 0 or (segment.end_ms is not None and segment.end_ms <= segment.start_ms):
                raise ValueError(f"Invalid segment interval on line {line}.")
            segments.append(segment)
    if not segments:
        raise ValueError("The manifest has no labeled segments.")
    validate_splits(segments, check_content=check_content)
    return segments


def validate_splits(segments: list[Segment], *, check_content: bool = True) -> None:
    groups: dict[tuple[str, object], str] = {}
    videos: dict[Path, list[Segment]] = defaultdict(list)
    hashes: dict[Path, str] = {}
    content_paths: dict[str, Path] = {}
    for segment in segments:
        keys = [("source", segment.source_id), ("video", segment.video)]
        if segment.subject_id:
            keys.append(("subject", segment.subject_id))
        if check_content:
            if segment.video not in hashes:
                with segment.video.open("rb") as stream:
                    hashes[segment.video] = hashlib.file_digest(stream, "sha256").hexdigest()
            keys.append(("content", hashes[segment.video]))
        for key in keys:
            if groups.setdefault(key, segment.split) != segment.split:
                raise ValueError(f"Split leakage for {key[0]} {key[1]}.")
        if check_content:
            first_path = content_paths.setdefault(hashes[segment.video], segment.video)
            if first_path != segment.video:
                raise ValueError(f"Exact video copy in split {segment.split}: {first_path} and {segment.video}.")
        videos[segment.video].append(segment)

    for video, rows in videos.items():
        ordered = sorted(rows, key=lambda row: row.start_ms)
        for previous, current in zip(ordered, ordered[1:]):
            if previous.end_ms is None or previous.end_ms > current.start_ms:
                raise ValueError(f"Overlapping annotation intervals for {video}.")


def describe_manifest(segments: list[Segment]) -> dict:
    result = {}
    for split in SPLITS:
        rows = [row for row in segments if row.split == split]
        result[split] = {
            "subjects": len({row.subject_id for row in rows if row.subject_id}),
            "original_videos": len({row.source_id for row in rows}),
            "segments_per_class": dict(Counter(row.label for row in rows)),
            "views": dict(Counter(row.view for row in rows)),
            "licenses": sorted({row.license for row in rows}),
        }
    return result


def _resize(frame: VideoFrame, max_width: int) -> VideoFrame:
    height, width = frame.bgr.shape[:2]
    if width <= max_width:
        return frame
    bgr = cv2.resize(frame.bgr, (max_width, max(1, round(height * max_width / width))),
                     interpolation=cv2.INTER_AREA)
    return VideoFrame(frame.index, frame.timestamp_ms, bgr)


def prepare(
    segments: list[Segment], model: Path, output: Path, spec: WindowSpec,
    *, pose_step_ms: int = 0, max_width: int = 640,
) -> dict:
    if pose_step_ms < 0 or max_width < 1:
        raise ValueError("Pose step must be nonnegative and maximum image width positive.")
    if output.exists():
        raise FileExistsError(output)
    validate_splits(segments)
    by_video: dict[Path, list[tuple[int, Segment]]] = defaultdict(list)
    for index, segment in enumerate(segments):
        by_video[segment.video].append((index, segment))
    metadata = []
    vectors = []
    stats = describe_manifest(segments)
    decoded = pose_frames = 0

    for index, (video, annotations) in enumerate(by_video.items(), start=1):
        ordered = iter(sorted(annotations, key=lambda entry: entry[1].start_ms))
        segment_index, current = next(ordered)
        next_pose = current.start_ms
        features = FeatureExtractor()
        windows = CausalWindows(spec)
        with OpenCVSource(video) as source, MediaPipePoseEstimator(PoseConfig(model)) as estimator:
            for frame in source.frames():
                decoded += 1
                now = frame.timestamp_ms
                while current.end_ms is not None and now >= current.end_ms:
                    upcoming = next(ordered, None)
                    if upcoming is None:
                        break
                    segment_index, current = upcoming
                    windows = CausalWindows(spec)
                    features = FeatureExtractor()
                    next_pose = current.start_ms
                if current.end_ms is not None and now >= current.end_ms:
                    break
                if now < next_pose:
                    continue
                if pose_step_ms:
                    next_pose += ((now - next_pose) // pose_step_ms + 1) * pose_step_ms
                frame = _resize(frame, max_width)
                result = estimator.estimate(frame)
                pose_frames += 1
                height, width = frame.bgr.shape[:2]
                row = features.extract(frame.index, now, result.landmarks, width, height)
                for window in windows.push(now, frame_vector(row, result.landmarks, width, height)):
                    vectors.append(window.values)
                    metadata.append((current.label, current.split, current.subject_id, current.source_id,
                                     window.start_ms, window.end_ms, segment_index))
        if index % 20 == 0 or index == len(by_video):
            print(f"Prepared {index}/{len(by_video)} videos, {len(vectors)} windows", flush=True)

    if not vectors:
        raise ValueError("No full windows fit the annotated segments.")
    labels, splits, subjects, sources, starts, ends, segment_indices = zip(*metadata, strict=True)
    for split in SPLITS:
        stats[split]["windows_per_class"] = dict(Counter(label for label, key in zip(labels, splits)
                                                         if key == split))
    values = np.stack(vectors)
    assert values.shape[1:] == (spec.frames, FEATURE_COUNT)
    report = {"splits": stats, "decoded_frames": decoded, "pose_frames": pose_frames,
              "pose_step_ms": pose_step_ms, "max_width": max_width,
              "window": asdict(spec), "feature_version": FEATURE_VERSION}
    segment_catalog = [{**asdict(segment), "video": segment.video.name} for segment in segments]
    with output.open("xb") as stream:
        np.savez_compressed(
            stream, values=values, observed=np.isfinite(values),
            y=np.array([CLASSES.index(label) for label in labels]),
            split=np.array(splits), subject=np.array(subjects), source=np.array(sources),
            start_ms=np.array(starts), end_ms=np.array(ends), segment=np.array(segment_indices),
            segments=json.dumps(segment_catalog), metadata=json.dumps(report),
        )
    return report

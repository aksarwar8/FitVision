"""Opt-in equipment and foreground stages for the shared workout pipeline."""

import csv
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from io import StringIO
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np

from .association import WristAssociator, pose_pixels
from .equipment import CLASSES, DetectionConfig, YoloXDetector
from .equipment.detector import draw_box, validate_size
from .equipment.sources import file_digest, read_json
from .movement import MovementFrame, movement_consistency, repetition_movement
from .pose import PoseResult
from .segmentation import PersonSegmenter, render_foreground
from .tracking import EquipmentTracker, TrackConfig, box_center
from .video import VideoFrame


@dataclass(frozen=True, slots=True)
class V2Options:
    equipment_model: Path | None = None
    segmentation_model: Path | None = None
    segmentation_mode: str = "overlay"
    model_size: int = 416
    backend: str = "opencv"
    detection_interval: int = 1
    motion_details: bool = False
    runtime_threads: int = 1
    equipment_selection: Path | None = None

    def __post_init__(self):
        validate_size(self.model_size)
        if (self.segmentation_mode not in ("overlay", "suppress") or self.backend not in ("opencv", "ort")
                or min(self.detection_interval, self.runtime_threads) < 1):
            raise ValueError("Invalid optional workout settings.")

    @property
    def enabled(self) -> bool:
        return bool(self.equipment_model or self.segmentation_model or self.motion_details)


@dataclass(frozen=True, slots=True)
class V2Result:
    report: dict
    tracks_csv: bytes
    movement_csv: bytes


class V2Workout:
    def __init__(self, options: V2Options):
        self.options = options
        self.detector = None
        self.segmenter = None
        self.tracker = None
        self.associator = None
        self.frames: list[MovementFrame] = []
        self.track_rows: list[dict] = []
        self.segment_rows: list[dict] = []
        self.durations: dict[str, list[float]] = {key: [] for key in (
            "pose", "detector", "tracking", "association", "segmentation", "v2_overlays", "encoder_write"
        )}
        self.initialization_ms = 0.

    def open(self, stack: ExitStack):
        start = perf_counter_ns()
        if self.options.equipment_model is not None:
            high_score, nms = .45, .45
            if self.options.equipment_selection is not None:
                selected = read_json(self.options.equipment_selection)
                if (selected.get("split") != "val"
                        or selected.get("model_sha256") != file_digest(self.options.equipment_model)
                        or selected.get("input_size") != self.options.model_size
                        or selected.get("backend") != self.options.backend
                        or selected.get("threads") != self.options.runtime_threads):
                    raise ValueError("Equipment selection does not match the configured model or runtime settings.")
                high_score = selected["chosen"]["confidence"]
                nms = selected["chosen"]["nms"]
            track = TrackConfig(high_score=high_score, low_score=min(.10, high_score / 2),
                                detection_interval=self.options.detection_interval)
            self.detector = YoloXDetector(self.options.equipment_model, self.options.model_size,
                                         DetectionConfig(confidence=track.low_score, nms_iou=nms),
                                         backend=self.options.backend,
                                         threads=self.options.runtime_threads)
            self.tracker = EquipmentTracker(track)
            self.associator = WristAssociator()
        if self.options.segmentation_model is not None:
            self.segmenter = stack.enter_context(PersonSegmenter(self.options.segmentation_model))
        self.initialization_ms = (perf_counter_ns() - start) / 1e6

    def record(self, stage: str, start: int) -> None:
        self.durations[stage].append((perf_counter_ns() - start) / 1e6)

    def prepare_preview(self, frame: VideoFrame):
        if self.segmenter is None:
            return frame.bgr
        start = perf_counter_ns()
        foreground = self.segmenter.segment(frame)
        self.record("segmentation", start)
        self.segment_rows.append({"timestamp_ms": frame.timestamp_ms, "foreground_coverage": foreground.coverage,
                                  "mean_person_confidence": foreground.mean_foreground_confidence})
        start = perf_counter_ns()
        image = render_foreground(frame.bgr, foreground, self.options.segmentation_mode)
        self.record("v2_overlays", start)
        return image

    def consume(self, frame: VideoFrame, pose: PoseResult, annotated: np.ndarray) -> None:
        self.durations["pose"].append(pose.inference_ns / 1e6)
        if self.detector is None:
            return
        detections = None
        if self.tracker.needs_detection(frame.index):
            start = perf_counter_ns()
            detections = self.detector.detect(frame.bgr)
            self.record("detector", start)
        start = perf_counter_ns()
        tracks = self.tracker.update(frame.timestamp_ms, detections)
        self.record("tracking", start)
        height, width = frame.bgr.shape[:2]
        start = perf_counter_ns()
        hands = self.associator.update(frame.timestamp_ms, pose, tracks, width, height)
        self.frames.append(MovementFrame(frame.timestamp_ms, hands))
        self.record("association", start)
        start = perf_counter_ns()
        for track in tracks:
            if track.state == "tentative":
                continue
            color = (78, 240, 130) if track.point.observed else (205, 178, 95)
            box = track.point.box
            x, y = box_center(box)
            self.track_rows.append({
                "timestamp_ms": frame.timestamp_ms, "track_id": track.id, "label": CLASSES[track.class_id],
                "state": track.state, "observed": track.point.observed, "last_detection_score": track.confidence,
                "center_x_px": x, "center_y_px": y, "x1_px": box.x1, "y1_px": box.y1,
                "x2_px": box.x2, "y2_px": box.y2,
            })
            status = "" if track.point.observed else " (predicted)"
            draw_box(annotated, box, f"{CLASSES[track.class_id]} #{track.id}{status}", color)
            tail = track.trajectory[-25:]
            for a, b in zip(tail, tail[1:]):
                if a.observed and b.observed:
                    cv2.line(annotated, tuple(map(round, box_center(a.box))),
                             tuple(map(round, box_center(b.box))), color, 2)
        points, _ = pose_pixels(pose, width, height, .55)
        for hand in hands:
            index = 15 if hand.side == "left" else 16
            if hand.state == "held" and index in points:
                wrist = tuple(map(round, points[index][0]))
                center = tuple(map(round, hand.center_px))
                cv2.line(annotated, wrist, center, (255, 205, 45), 1)
                cv2.putText(annotated, hand.side[0].upper(), wrist, cv2.FONT_HERSHEY_SIMPLEX,
                            .5, (255, 205, 45), 1, cv2.LINE_AA)
        self.record("v2_overlays", start)

    def result(self, repetitions) -> V2Result:
        movements = [repetition_movement(rep, self.frames) for rep in repetitions]
        motion_rows = [asdict(item) for item in movements]
        flattened = []
        for row in motion_rows:
            flat = {key: value for key, value in row.items() if key not in ("left", "right")}
            for side in ("left", "right"):
                flat.update({f"{side}_{key}": value for key, value in row[side].items() if key != "side"})
            flattened.append(flat)
        report = {
            "mode": "equipment-assisted" if self.detector is not None else "pose-only",
            "equipment_backend": self.options.backend if self.detector is not None else None,
            "detection_interval": self.options.detection_interval if self.detector is not None else None,
            "equipment_validation_selection": (self.options.equipment_selection.name
                                                if self.options.equipment_selection else None),
            "tracks": self.track_rows,
            "associations": [asdict(frame) for frame in self.frames],
            "repetition_movement": motion_rows, "movement_consistency": movement_consistency(movements),
            "foreground": self.segment_rows,
            "timing": {
                "initialization_ms": self.initialization_ms,
                **{stage: {"calls": len(values), "p50_ms": float(np.median(values)),
                           "p95_ms": float(np.percentile(values, 95))}
                   for stage, values in self.durations.items() if values},
            },
        }
        return V2Result(report, _csv(self.track_rows), _csv(flattened))


def _csv(rows: list[dict]) -> bytes:
    stream = StringIO()
    if rows:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return stream.getvalue().encode("utf-8")

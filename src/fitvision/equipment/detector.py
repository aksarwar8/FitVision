"""CPU adapter for a decoded, fixed-shape LibreYOLO YOLOX ONNX export."""

from collections.abc import Iterable
from dataclasses import dataclass
from math import ceil, isfinite
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image

CLASSES = ("dumbbell", "barbell")


@dataclass(frozen=True, slots=True)
class Box:
    """Continuous pixel-edge coordinates in the original image, in xyxy order."""

    x1: float
    y1: float
    x2: float
    y2: float

    def __post_init__(self) -> None:
        if not all(isfinite(v) for v in self.xyxy) or not (
            0 <= self.x1 < self.x2 and 0 <= self.y1 < self.y2
        ):
            raise ValueError(f"Invalid bounding box: {self.xyxy}")

    @property
    def xyxy(self) -> tuple[float, float, float, float]:
        return self.x1, self.y1, self.x2, self.y2

    @property
    def xywh(self) -> tuple[float, float, float, float]:
        return self.x1, self.y1, self.x2 - self.x1, self.y2 - self.y1

    def iou(self, other: "Box") -> float:
        overlap_w = max(0, min(self.x2, other.x2) - max(self.x1, other.x1))
        overlap_h = max(0, min(self.y2, other.y2) - max(self.y1, other.y1))
        overlap = overlap_w * overlap_h
        return overlap / (self.xywh[2] * self.xywh[3] + other.xywh[2] * other.xywh[3] - overlap)


@dataclass(frozen=True, slots=True)
class Detection:
    box: Box
    class_id: int
    confidence: float

    def __post_init__(self) -> None:
        if not isinstance(self.box, Box):
            raise ValueError("Detection requires a Box.")
        if type(self.class_id) is not int or not 0 <= self.class_id < len(CLASSES):
            raise ValueError(f"Unknown equipment class: {self.class_id}")
        if not 0 <= self.confidence <= 1:
            raise ValueError("Confidence must be between 0 and 1.")

    @property
    def label(self) -> str:
        return CLASSES[self.class_id]


class Detector(Protocol):
    def detect(self, bgr: NDArray[np.uint8]) -> tuple[Detection, ...]:
        """Detect equipment in one BGR uint8 image."""


def validate_image(bgr: NDArray[np.uint8]) -> None:
    if not isinstance(bgr, np.ndarray) or bgr.dtype != np.uint8 or (
        bgr.ndim != 3 or bgr.shape[2] != 3 or not bgr.size
    ):
        raise ValueError("Expected a nonempty H x W x 3 BGR uint8 image.")


def validate_size(size: int) -> None:
    if type(size) is not int or size < 32 or size % 32:
        raise ValueError("Input size must be a positive multiple of 32.")


def preprocess(bgr: NDArray[np.uint8], size: int) -> tuple[NDArray[np.float32], float]:
    validate_image(bgr)
    validate_size(size)
    h, w = bgr.shape[:2]
    ratio = min(size / w, size / h)
    shape = (max(1, int(w * ratio)), max(1, int(h * ratio)))
    # PIL bilinear matches the LibreYOLO validation resize. Channel order stays BGR.
    resized = np.asarray(Image.fromarray(bgr).resize(shape, Image.Resampling.BILINEAR))
    padded = np.full((size, size, 3), 114, dtype=np.float32)
    padded[:shape[1], :shape[0]] = resized
    return np.ascontiguousarray(padded.transpose(2, 0, 1)[None]), ratio


@dataclass(frozen=True, slots=True)
class DetectionConfig:
    confidence: float = 0.25
    nms_iou: float = 0.45
    max_detections: int = 300

    def __post_init__(self) -> None:
        if not 0 <= self.confidence <= 1 or not 0 < self.nms_iou <= 1:
            raise ValueError("Invalid confidence or NMS threshold.")
        if type(self.max_detections) is not int or self.max_detections < 1:
            raise ValueError("max_detections must be a positive integer.")


def postprocess(output: NDArray, width: int, height: int, ratio: float,
                config: DetectionConfig) -> tuple[Detection, ...]:
    """Invert letterboxing, clip to the frame and run stable class-aware NMS."""
    if output.ndim != 3 or output.shape[0] != 1 or output.shape[2] != 5 + len(CLASSES):
        raise ValueError(f"Expected decoded YOLOX output [1, anchors, 7], got {output.shape}.")
    if width < 1 or height < 1 or not isfinite(ratio) or ratio <= 0:
        raise ValueError("Invalid image dimensions or resize ratio.")
    rows = output[0]
    valid = np.isfinite(rows).all(axis=1) & (rows[:, 2:4] > 0).all(axis=1)
    valid &= ((rows[:, 4:] >= 0) & (rows[:, 4:] <= 1)).all(axis=1)
    rows = rows[valid].astype(np.float64)
    classes = rows[:, 5:].argmax(axis=1)
    scores = rows[:, 4] * rows[np.arange(len(rows)), classes + 5]
    confident = scores >= config.confidence
    rows, classes, scores = rows[confident], classes[confident], scores[confident]
    corners = np.column_stack((rows[:, :2] - rows[:, 2:4] / 2, rows[:, :2] + rows[:, 2:4] / 2))
    corners = np.clip(corners / ratio, 0, (width, height, width, height))
    valid = (corners[:, 2:] > corners[:, :2]).all(axis=1)
    corners, classes, scores = corners[valid], classes[valid], scores[valid]
    areas = (corners[:, 2] - corners[:, 0]) * (corners[:, 3] - corners[:, 1])
    order = np.argsort(-scores, kind="stable")
    kept = []
    while order.size and len(kept) < config.max_detections:
        first, rest = order[0], order[1:]
        kept.append(Detection(Box(*map(float, corners[first])), int(classes[first]), float(scores[first])))
        overlap = np.minimum(corners[first, 2:], corners[rest, 2:])
        overlap -= np.maximum(corners[first, :2], corners[rest, :2])
        intersection = np.maximum(overlap, 0).prod(axis=1)
        iou = intersection / (areas[first] + areas[rest] - intersection)
        order = rest[(classes[rest] != classes[first]) | (iou <= config.nms_iou)]
    return tuple(kept)


class YoloXDetector:
    """Load a FitVision two-class ONNX export. One detector instance per stream."""

    def __init__(self, model: Path, size: int = 416,
                 config: DetectionConfig = DetectionConfig(), *, backend: str = "opencv",
                 threads: int = 1) -> None:
        validate_size(size)
        if not model.is_file() or model.suffix.lower() != ".onnx":
            raise ValueError(f"Expected a local ONNX model: {model}")
        self.size = size
        self.config = config
        if backend == "opencv":
            net = cv2.dnn.readNetFromONNX(str(model))
            net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
            net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

            def forward(tensor):
                net.setInput(tensor)
                return net.forward()

            self.forward = forward
        elif backend == "ort":
            import onnxruntime as ort

            if threads < 1:
                raise ValueError("ONNX Runtime thread count must be positive.")
            options = ort.SessionOptions()
            options.intra_op_num_threads = threads
            session = ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])
            (input_spec,) = session.get_inputs()
            if input_spec.shape != [1, 3, size, size] or len(session.get_outputs()) != 1:
                raise ValueError("Expected one fixed-shape YOLOX input and one output.")
            self.forward = lambda tensor: session.run(None, {input_spec.name: tensor})[0]
        else:
            raise ValueError(f"Unsupported equipment backend: {backend}")

    def detect(self, bgr: NDArray[np.uint8]) -> tuple[Detection, ...]:
        tensor, ratio = preprocess(bgr, self.size)
        output = self.forward(tensor)
        expected_anchors = sum((self.size // stride) ** 2 for stride in (8, 16, 32))
        if output.ndim != 3 or output.shape[1] != expected_anchors:
            raise ValueError("ONNX output does not match the configured YOLOX input size.")
        h, w = bgr.shape[:2]
        return postprocess(output, w, h, ratio, self.config)


def draw_box(image: NDArray[np.uint8], box: Box, text: str, color: tuple[int, int, int]) -> None:
    start = int(box.x1), int(box.y1)
    end = ceil(box.x2) - 1, ceil(box.y2) - 1
    cv2.rectangle(image, start, end, color, 2)
    cv2.putText(image, text, (start[0], max(13, start[1] - 4)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)


def draw_detections(bgr: NDArray[np.uint8], detections: Iterable[Detection]) -> NDArray[np.uint8]:
    validate_image(bgr)
    output = bgr.copy()
    for item in detections:
        draw_box(output, item.box, f"{item.label} {item.confidence:.2f}",
                 ((68, 225, 112), (40, 185, 255))[item.class_id])
    return output

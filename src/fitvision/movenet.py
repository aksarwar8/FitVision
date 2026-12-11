"""Optional MoveNet SinglePose Lightning CPU adapter for the shared pose contract."""

from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np

from .pose import Landmark, PoseResult
from .video import VideoFrame

# COCO keypoint order mapped to semantically equivalent BlazePose indices.
COCO_TO_BLAZE = (0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28)
MOVENET_SHA256 = "0fac2226112d0371903ca86e3853cec24ef603a0b2f96f589b180f0ebdd135ab"


def decode_keypoints(output, width: int, height: int, scaled_width: int, scaled_height: int,
                     left: int, top: int, size: int) -> tuple[Landmark, ...]:
    tensor = np.asarray(output)
    if tensor.shape != (1, 1, 17, 3):
        raise ValueError("Unexpected MoveNet output shape.")
    points = []
    for index, (y, x, confidence) in zip(COCO_TO_BLAZE, tensor[0, 0], strict=True):
        if not np.isfinite((x, y, confidence)).all() or not 0 <= confidence <= 1:
            continue
        px, py = (x * size - left) / scaled_width, (y * size - top) / scaled_height
        if 0 <= px <= 1 and 0 <= py <= 1 and width > 0 and height > 0:
            # The shared record requires z. MoveNet depth is unavailable; no world points are emitted.
            points.append(Landmark(index, float(px), float(py), 0., float(confidence)))
    return tuple(points)


class MoveNetPoseEstimator:
    def __init__(self, path: Path, *, threads: int = 2):
        if threads < 1:
            raise ValueError("MoveNet needs at least one CPU thread.")
        self.path, self.threads = path, threads
        self.interpreter = None

    def __enter__(self):
        if self.interpreter is not None:
            raise RuntimeError("MoveNet adapter is already open.")
        if not self.path.is_file():
            raise FileNotFoundError(self.path)
        from ai_edge_litert.interpreter import Interpreter

        interpreter = Interpreter(model_path=str(self.path), num_threads=self.threads)
        interpreter.allocate_tensors()
        inputs, outputs = interpreter.get_input_details(), interpreter.get_output_details()
        if (len(inputs) != 1 or len(outputs) != 1 or tuple(inputs[0]["shape"]) != (1, 192, 192, 3)
                or inputs[0]["dtype"] not in (np.uint8, np.int32)
                or tuple(outputs[0]["shape"]) != (1, 1, 17, 3) or outputs[0]["dtype"] != np.float32):
            raise ValueError("Provide a compatible MoveNet SinglePose Lightning TFLite model.")
        self.input, self.output = inputs[0], outputs[0]
        self.interpreter = interpreter
        return self

    def __exit__(self, *exc):
        self.interpreter = None

    def estimate(self, frame: VideoFrame) -> PoseResult:
        if self.interpreter is None:
            raise RuntimeError("Open MoveNet before processing frames.")
        size = 192
        h, w = frame.bgr.shape[:2]
        ratio = size / max(w, h)
        scaled_width, scaled_height = max(1, round(w * ratio)), max(1, round(h * ratio))
        left, top = (size - scaled_width) // 2, (size - scaled_height) // 2
        pixels = np.zeros((1, size, size, 3), dtype=self.input["dtype"])
        resized = cv2.resize(frame.bgr, (scaled_width, scaled_height), interpolation=cv2.INTER_LINEAR)
        pixels[0, top:top + scaled_height, left:left + scaled_width] = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        self.interpreter.set_tensor(self.input["index"], pixels)
        start = perf_counter_ns()
        self.interpreter.invoke()
        inference = perf_counter_ns() - start
        points = decode_keypoints(self.interpreter.get_tensor(self.output["index"]), w, h,
                                  scaled_width, scaled_height, left, top, size)
        return PoseResult(points, inference)

"""Opt-in CPU person segmentation using MediaPipe Tasks."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .video import VideoFrame


@dataclass(frozen=True, slots=True)
class Foreground:
    probability: np.ndarray
    mask: np.ndarray
    coverage: float
    mean_foreground_confidence: float | None


def foreground_from_scores(scores: np.ndarray, width: int, height: int,
                           threshold: float = .5) -> Foreground:
    if (scores.ndim != 2 or not scores.size or not np.isfinite(scores).all()
            or min(width, height) < 1 or not 0 < threshold < 1):
        raise ValueError("Expected a finite foreground plane and valid image dimensions/threshold.")
    scaled = cv2.resize(scores.astype(np.float32, copy=False), (width, height),
                        interpolation=cv2.INTER_LINEAR)
    np.clip(scaled, 0., 1., out=scaled)
    mask = scaled >= threshold
    confidence = float(scaled[mask].mean()) if mask.any() else None
    return Foreground(scaled, mask, float(mask.mean()), confidence)


def render_foreground(bgr: np.ndarray, foreground: Foreground, mode: str) -> np.ndarray:
    if bgr.shape[:2] != foreground.mask.shape:
        raise ValueError("Foreground and video dimensions do not agree.")
    if mode == "suppress":
        return np.where(foreground.mask[..., None], bgr, bgr // 5).astype(np.uint8, copy=False)
    if mode == "overlay":
        output = bgr.copy()
        tint = np.array([35, 205, 125], dtype=np.float32)
        output[foreground.mask] = (.72 * output[foreground.mask] + .28 * tint).astype(np.uint8)
        return output
    raise ValueError(f"Unknown foreground visualization: {mode}")


class PersonSegmenter:
    def __init__(self, model: Path, threshold: float = .5):
        if not model.is_file() or not 0 < threshold < 1:
            raise ValueError("Expected a local segmentation model and valid mask threshold.")
        self.model = model
        self.threshold = threshold
        self._task = None

    def __enter__(self):
        import mediapipe as mp

        vision = mp.tasks.vision
        options = vision.ImageSegmenterOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(self.model),
                                              delegate=mp.tasks.BaseOptions.Delegate.CPU),
            running_mode=vision.RunningMode.VIDEO,
            output_confidence_masks=True,
            output_category_mask=False,
        )
        self._task = vision.ImageSegmenter.create_from_options(options)
        return self

    def __exit__(self, *_):
        if self._task is not None:
            self._task.close()
            self._task = None

    def segment(self, frame: VideoFrame) -> Foreground:
        import mediapipe as mp

        if self._task is None:
            raise RuntimeError("Open the person segmenter before processing frames.")
        rgb = cv2.cvtColor(frame.bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._task.segment_for_video(image, frame.timestamp_ms)
        masks = result.confidence_masks or ()
        if len(masks) == 1 and self._task.labels == ["selfie"]:
            # The pinned landscape binary exposes a single sigmoid selfie score.
            plane = masks[0].numpy_view()
        elif len(masks) == 2 and [label.lower() for label in self._task.labels] == ["background", "person"]:
            plane = masks[1].numpy_view()
        else:
            raise ValueError("Expected a MediaPipe Selfie foreground confidence mask.")
        if plane.ndim == 3 and plane.shape[-1] == 1:
            plane = plane[..., 0]
        return foreground_from_scores(plane, rgb.shape[1], rgb.shape[0], self.threshold)


def mask_overlap(prediction: np.ndarray, reference: np.ndarray) -> dict:
    if prediction.shape != reference.shape or prediction.ndim != 2 or not prediction.size:
        raise ValueError("Predicted and reference masks must be nonempty arrays of matching shape.")
    pred, truth = prediction.astype(bool), reference.astype(bool)
    overlap = int(np.count_nonzero(pred & truth))
    union = int(np.count_nonzero(pred | truth))
    size = int(np.count_nonzero(pred) + np.count_nonzero(truth))
    return {"iou": overlap / union if union else None,
            "dice": 2 * overlap / size if size else None,
            "intersection": overlap, "union": union, "pixel_count_sum": size}

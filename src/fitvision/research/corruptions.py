"""Deterministic image corruptions with an explicit spatial transform."""

from dataclasses import dataclass

import cv2
import numpy as np

NAMES = ("motion", "gaussian", "low-light", "occlusion", "downsample", "jpeg", "rotation")


@dataclass(frozen=True, slots=True)
class Corruption:
    name: str = "clean"
    severity: int = 0

    def __post_init__(self):
        if (self.name == "clean" and self.severity != 0 or self.name != "clean"
                and (self.name not in NAMES or self.severity not in (1, 2))):
            raise ValueError("Corruption severity must be one or two; clean uses zero.")

    def apply(self, image):
        severity, name = self.severity, self.name
        h, w = image.shape[:2]
        matrix = np.array([[1., 0., 0.], [0., 1., 0.]])
        result = image
        if name == "motion":
            span = 9 if severity == 1 else 23
            kernel = np.zeros((span, span), np.float32)
            kernel[span // 2, :] = 1 / span
            result = cv2.filter2D(image, -1, kernel)
        elif name == "gaussian":
            result = cv2.GaussianBlur(image, (0, 0), 2 if severity == 1 else 5)
        elif name == "low-light":
            gain = .48 if severity == 1 else .20
            result = (image.astype(np.float32) * gain).astype(np.uint8)
        elif name == "occlusion":
            half_w, half_h = ((.10, .13) if severity == 1 else (.19, .23))
            result = image.copy()
            result[int(h*(.51-half_h)):int(h*(.51+half_h)), int(w*(.50-half_w)):int(w*(.50+half_w))] = 48
        elif name == "downsample":
            fraction = .5 if severity == 1 else .23
            tiny = cv2.resize(image, (max(1, int(w*fraction)), max(1, int(h*fraction))), interpolation=cv2.INTER_AREA)
            result = cv2.resize(tiny, (w, h), interpolation=cv2.INTER_LINEAR)
        elif name == "jpeg":
            success, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 20 if severity == 1 else 5])
            if not success:
                raise ValueError("JPEG encoder failed.")
            result = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        elif name == "rotation":
            matrix = cv2.getRotationMatrix2D((w / 2, h / 2), 12 if severity == 1 else 27, 1.)
            result = cv2.warpAffine(image, matrix, (w, h), borderValue=(40, 40, 40))
        return result, matrix


def conditions():
    return (Corruption(), *(Corruption(name, level) for name in NAMES for level in (1, 2)))

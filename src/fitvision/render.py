"""Draw the BlazePose skeleton using OpenCV."""

from math import isfinite
from typing import TYPE_CHECKING

import cv2
import numpy as np
from numpy.typing import NDArray

from .features import JOINT_TYPES, FrameFeatures
from .pose import Landmark
from .repetitions import Counter

if TYPE_CHECKING:
    from .recognition.live import AutomaticCounter

# Landmark indices and links follow the Google Pose Landmarker topology.
POSE_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 7),
    (0, 4), (4, 5), (5, 6), (6, 8), (9, 10),
    (11, 12), (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (27, 29), (27, 31), (29, 31),
    (24, 26), (26, 28), (28, 30), (28, 32), (30, 32),
)


def draw_pose(
    image: NDArray[np.uint8], landmarks: tuple[Landmark, ...], min_visibility: float = 0.5
) -> NDArray[np.uint8]:
    """Return an annotated copy and leave the source image available to callers."""
    annotated = image.copy()
    height, width = image.shape[:2]
    pixels: dict[int, tuple[int, int]] = {}

    for point in landmarks:
        if point.visibility is None or not isfinite(point.visibility):
            continue
        if point.visibility < min_visibility:
            continue
        if not (0 <= point.x <= 1 and 0 <= point.y <= 1):
            continue
        pixels[point.index] = (
            min(int(point.x * width), width - 1),
            min(int(point.y * height), height - 1),
        )

    for start, end in POSE_CONNECTIONS:
        if start in pixels and end in pixels:
            cv2.line(annotated, pixels[start], pixels[end], (80, 210, 70), 2, cv2.LINE_AA)
    for position in pixels.values():
        cv2.circle(annotated, position, 3, (70, 210, 255), -1, cv2.LINE_AA)
    return annotated


def draw_joint_angles(image: NDArray[np.uint8], features: FrameFeatures) -> None:
    """Add a bilateral smoothed-angle readout to an already annotated preview."""
    height, width = image.shape[:2]
    scale = min(0.72, width / 320, height / 270)
    row_height = max(1, round(30 * scale))
    padding = max(1, round(12 * scale))
    rows = [("Joint (deg)", "Left", "Right")]
    for name in JOINT_TYPES:
        values = []
        for side in ("left", "right"):
            angle = features.joints[f"{side}_{name}"].smoothed_deg
            values.append("--" if angle is None else f"{angle:.0f}")
        rows.append((name.capitalize(), *values))
    font = cv2.FONT_HERSHEY_SIMPLEX
    widths = [max(cv2.getTextSize(text, font, scale, 1)[0][0] for text in column)
              for column in zip(*rows, strict=True)]
    columns = [padding, widths[0] + 2 * padding, widths[0] + widths[1] + 3 * padding]
    cv2.rectangle(image, (0, 0), (sum(widths) + 4 * padding, row_height * len(rows) + padding),
                  (25, 25, 25), -1)
    for index, row in enumerate(rows, start=1):
        for x, label in zip(columns, row, strict=True):
            cv2.putText(image, label, (x, row_height * index), font, scale, (245, 245, 245), 1, cv2.LINE_AA)


def draw_repetitions(image: NDArray[np.uint8], counter: Counter) -> None:
    """Draw a compact repetition readout along the bottom of the preview."""
    height, width = image.shape[:2]
    scale = min(0.7, width / 620, height / 200)
    line_height = max(1, round(30 * scale))
    padding = max(1, round(10 * scale))
    profile = counter.profile
    label = profile.name.replace("-", " ").capitalize()
    side = counter.measurement_side or counter.profile.strategy
    primary = "--" if counter.primary_angle is None else f"{counter.primary_angle:.0f}"
    secondary = "--" if counter.secondary_angle is None else f"{counter.secondary_angle:.0f}"
    lines = (
        f"{label}   Reps {counter.repetitions}   {counter.phase.value}",
        f"{side.capitalize()}   {profile.primary_joint} {primary} / "
        f"{profile.secondary_joint} {secondary} deg",
    )
    top = max(0, height - 2 * line_height - 2 * padding)
    panel_width = max(cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][0]
                      for text in lines) + 2 * padding
    cv2.rectangle(image, (0, top), (panel_width, height - 1), (25, 25, 25), -1)
    for index, text in enumerate(lines, start=1):
        cv2.putText(image, text, (padding, top + index * line_height), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, (245, 245, 245), 1, cv2.LINE_AA)


def draw_automatic_repetitions(image: NDArray[np.uint8], automatic: "AutomaticCounter") -> None:
    """Show the latest prediction beside the routed exercise and session count."""
    height, width = image.shape[:2]
    if automatic.active is not None:
        draw_repetitions(image, automatic.active)
    prediction = automatic.prediction
    label = prediction.label if prediction is not None else "unknown"
    confidence = (f" ({prediction.confidence:.0%})"
                  if prediction is not None and label != "unknown" and prediction.confidence is not None else "")
    route = automatic.switch.label
    phase = automatic.active.phase.value if automatic.active is not None else "unknown"
    lines = (f"Prediction: {label}{confidence}", f"Route: {route} | {phase} | Total: {automatic.repetitions}")
    scale = min(0.65, width / 700, height / 270)
    line_height = max(1, round(31 * scale))
    padding = max(1, round(10 * scale))
    panel_width = max(cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][0]
                      for line in lines) + 2 * padding
    left = max(0, width - panel_width)
    cv2.rectangle(image, (left, 0), (width - 1, 2 * line_height + padding), (25, 25, 25), -1)
    for index, line in enumerate(lines, start=1):
        cv2.putText(image, line, (left + padding, index * line_height), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, (245, 245, 245), 1, cv2.LINE_AA)

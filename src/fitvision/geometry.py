"""Geometry for image-space landmarks, with missing or invalid results explicit."""

from math import isfinite

import numpy as np
from numpy.typing import ArrayLike, NDArray

MIN_LENGTH = 1e-9


def normalized_to_pixels(points: ArrayLike, width: int, height: int) -> NDArray[np.float64]:
    """Scale normalized x and y independently. Invalid points become NaN rows."""
    if width <= 0 or height <= 0 or not (isfinite(width) and isfinite(height)):
        raise ValueError("Image dimensions must be finite and positive.")
    coordinates = np.asarray(points, dtype=np.float64)
    if not coordinates.ndim or coordinates.shape[-1] != 2:
        raise ValueError("Expected points with x and y coordinates.")
    valid = np.all(np.isfinite(coordinates) & (coordinates >= 0) & (coordinates <= 1), axis=-1)
    return np.where(valid[..., None], coordinates, np.nan) * [width, height]


def joint_angles_degrees(triplets: ArrayLike) -> NDArray[np.float64]:
    """Compute unsigned angles at the middle point of (..., 3, 2 or 3) arrays."""
    points = np.asarray(triplets, dtype=np.float64)
    if points.ndim < 2 or points.shape[-2] != 3 or points.shape[-1] not in (2, 3):
        raise ValueError("Expected triplets of two- or three-dimensional points.")
    with np.errstate(invalid="ignore", over="ignore"):
        arms = points[..., (0, 2), :] - points[..., 1:2, :]
        # Scaling first keeps the norm stable even for very large finite vectors.
        scale = np.max(np.abs(arms), axis=-1, keepdims=True)
        usable = np.isfinite(scale) & (scale > 0)
        scaled = arms / np.where(usable, scale, np.nan)
        scaled_norm = np.linalg.norm(scaled, axis=-1, keepdims=True)
        units = scaled / np.where(scale > MIN_LENGTH / scaled_norm, scaled_norm, np.nan)
        first, second = units[..., 0, :], units[..., 1, :]
        dot = np.clip(np.sum(first * second, axis=-1), -1.0, 1.0)
        perpendicular = first - dot[..., None] * second
        return np.degrees(np.arctan2(np.linalg.norm(perpendicular, axis=-1), dot))


def joint_angle(a: ArrayLike | None, vertex: ArrayLike | None, b: ArrayLike | None) -> float | None:
    """Compute one angle in degrees, or return None when it is undefined."""
    if a is None or vertex is None or b is None:
        return None
    angle = float(joint_angles_degrees([a, vertex, b]))
    return angle if isfinite(angle) else None


def euclidean_distance(a: ArrayLike | None, b: ArrayLike | None) -> float | None:
    """Return distance in coordinate units for a pair of 2D or 3D points."""
    if a is None or b is None:
        return None
    first, second = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if first.shape != second.shape or first.shape not in ((2,), (3,)):
        raise ValueError("Expected two points of the same dimension (2D or 3D).")
    with np.errstate(invalid="ignore", over="ignore"):
        distance = float(np.hypot.reduce(first - second))
    return distance if isfinite(distance) else None


def body_relative_distance(
    a: ArrayLike | None, b: ArrayLike | None,
    reference_a: ArrayLike | None, reference_b: ArrayLike | None,
) -> float | None:
    """Divide point distance by a reference segment measured in the same space."""
    distance = euclidean_distance(a, b)
    reference = euclidean_distance(reference_a, reference_b)
    if distance is None or reference is None or reference <= MIN_LENGTH:
        return None
    normalized = distance / reference
    return normalized if isfinite(normalized) else None

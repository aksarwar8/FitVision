import numpy as np
import pytest

from fitvision.geometry import (
    body_relative_distance,
    euclidean_distance,
    joint_angle,
    joint_angles_degrees,
    normalized_to_pixels,
)


@pytest.mark.parametrize(
    ("last", "angle"), [((2, 0), 0), ((1, 1), 45), ((0, 1), 90), ((-1, 0), 180)]
)
def test_known_angles(last, angle):
    assert joint_angle((1, 0), (0, 0), last) == pytest.approx(angle, abs=1e-12)


def test_pixel_conversion_on_non_square_frame():
    triplet = [(0.75, 0.5), (0.5, 0.5), (0.75, 0.75)]
    pixels = normalized_to_pixels(triplet, 200, 100)
    np.testing.assert_array_equal(pixels, [(150, 50), (100, 50), (150, 75)])
    assert joint_angles_degrees(pixels) == pytest.approx(26.565051177)
    assert np.isnan(normalized_to_pixels([(-0.1, 0.5), (0, float("nan"))], 200, 100)).all()


def test_angle_handles_degenerate_missing_and_invalid_points():
    assert joint_angle((1, 0), (1, 0), (0, 1)) is None
    assert joint_angle((1e-12, 0), (0, 0), (1, 0)) is None
    assert joint_angle((1, 0), None, (0, 1)) is None
    assert joint_angle((1, 0), (0, 0), (0, float("inf"))) is None


def test_small_angle_and_large_finite_vectors_are_stable():
    assert joint_angle((1, 0), (0, 0), (1, 1e-10)) == pytest.approx(5.72957795e-9)
    assert joint_angle((1e200, 0), (0, 0), (0, 1e200)) == pytest.approx(90)
    assert joint_angle((0, 0, 1), (0, 0, 0), (1, 0, 1)) == pytest.approx(45)


def test_euclidean_and_body_relative_distances():
    assert euclidean_distance((0, 0), (3, 4)) == 5
    assert euclidean_distance((1, 4, 0), (1, 4, 9)) == 9
    assert euclidean_distance(None, (3, 4)) is None
    assert euclidean_distance((0, float("nan")), (3, 4)) is None
    assert body_relative_distance((0, 0), (3, 4), (1, 1), (1, 3)) == 2.5
    assert body_relative_distance((0, 0), (3, 4), (1, 1), (1, 1)) is None

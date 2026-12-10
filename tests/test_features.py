from math import cos, exp, radians, sin

import pytest

from fitvision.features import FeatureConfig, FeatureExtractor, JointMeasurement
from fitvision.pose import Landmark


def elbow(angle, side="left", *, visibility=0.9, presence=None):
    start = 11 if side == "left" else 12
    direction = radians(angle)
    return (
        Landmark(start, 0.75, 0.5, 0, 1),
        Landmark(start + 2, 0.5, 0.5, 0, 1),
        Landmark(start + 4, 0.5 + 0.25 * cos(direction), 0.5 + 0.25 * sin(direction),
                 0, visibility, presence),
    )


def test_quality_filter_and_bilateral_asymmetry():
    features = FeatureExtractor()
    landmarks = (*elbow(90), *elbow(45, "right", presence=0.65))
    row = features.extract(0, 0, landmarks, 100, 100)
    assert row.joints["left_elbow"] == JointMeasurement(90, 90, None)
    assert row.joints["right_elbow"].raw_deg == pytest.approx(45)
    assert row.asymmetry_deg["elbow"] == pytest.approx(45)
    assert row.asymmetry_deg["knee"] is None
    assert row.landmark_valid[15]
    assert row.landmark_valid[16]
    assert not row.landmark_valid[28]

    landmarks = (*elbow(90, visibility=0.49), *elbow(90, "right", presence=0.49))
    row = features.extract(1, 30, landmarks, 100, 100)
    assert row.joints["left_elbow"] == JointMeasurement(None, None, None)
    assert row.joints["right_elbow"].raw_deg is None
    assert row.asymmetry_deg["elbow"] is None
    assert not row.landmark_valid[15]
    assert not row.landmark_valid[16]


@pytest.mark.parametrize("wrist", [
    None,
    Landmark(15, 1.2, 0.5, 0, 1),
    Landmark(15, 0.6, 0.5, 0, None),
    Landmark(15, float("nan"), 0.5, 0, 1),
    Landmark(15, 0.6, 0.5, 0, 1, float("nan")),
])
def test_missing_invalid_or_unscored_landmarks_are_explicit(wrist):
    points = elbow(90)[:2]
    if wrist is not None:
        points += (wrist,)
    row = FeatureExtractor().extract(0, 0, points, 100, 100)
    assert not row.landmark_valid[15]
    assert row.joints["left_elbow"] == JointMeasurement(None, None, None)


def test_degenerate_joint_is_missing_even_with_three_valid_landmarks():
    points = (*elbow(90)[:2], Landmark(15, 0.5, 0.5, 0, 1))
    row = FeatureExtractor().extract(0, 0, points, 100, 100)
    assert all(row.landmark_valid[i] for i in (11, 13, 15))
    assert row.joints["left_elbow"].raw_deg is None


def test_ema_and_velocity_use_irregular_elapsed_timestamps():
    features = FeatureExtractor(FeatureConfig(smoothing_ms=100))
    first = features.extract(0, 0, elbow(0), 100, 100).joints["left_elbow"]
    second = features.extract(1, 50, elbow(90), 100, 100).joints["left_elbow"]
    third = features.extract(2, 200, elbow(90), 100, 100).joints["left_elbow"]
    assert first == JointMeasurement(0, 0, None)
    assert second.smoothed_deg == pytest.approx(90 * (1 - exp(-0.5)))
    assert second.velocity_deg_s == pytest.approx(second.smoothed_deg / 0.05)
    assert third.smoothed_deg == pytest.approx(90 * (1 - exp(-2)))
    assert third.velocity_deg_s == pytest.approx((third.smoothed_deg - second.smoothed_deg) / 0.15)


def test_missing_frames_preserve_short_gap_state_and_reset_long_gaps():
    features = FeatureExtractor(FeatureConfig(smoothing_ms=100, max_gap_ms=100))
    features.extract(0, 0, elbow(0), 100, 100)
    missing = features.extract(1, 40, (), 100, 100)
    short = features.extract(2, 100, elbow(90), 100, 100).joints["left_elbow"]
    missing_again = features.extract(3, 150, (), 100, 100)
    long = features.extract(4, 201, elbow(45), 100, 100).joints["left_elbow"]
    assert missing.joints["left_elbow"] == JointMeasurement(None, None, None)
    assert not any(missing.landmark_valid)
    assert short.smoothed_deg == pytest.approx(90 * (1 - exp(-1)))
    assert short.velocity_deg_s == pytest.approx(short.smoothed_deg / 0.1)
    assert missing_again.joints["left_elbow"] == JointMeasurement(None, None, None)
    assert long.raw_deg == pytest.approx(45)
    assert long.smoothed_deg == long.raw_deg
    assert long.velocity_deg_s is None


def test_zero_smoothing_and_timestamp_validation():
    features = FeatureExtractor(FeatureConfig(smoothing_ms=0))
    features.extract(0, 10, elbow(90), 100, 100)
    with pytest.raises(ValueError, match="strictly increasing"):
        features.extract(1, 10, elbow(0), 100, 100)
    row = features.extract(1, 110, elbow(0), 100, 100)
    assert row.joints["left_elbow"] == JointMeasurement(0, 0, -900)

import numpy as np

from fitvision.features import FeatureExtractor
from fitvision.pose import Landmark
from fitvision.render import draw_joint_angles, draw_pose


def test_missing_low_visibility_and_out_of_frame_points_are_skipped():
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    landmarks = (
        Landmark(11, 0.2, 0.5, 0.0, 0.2),
        Landmark(12, 0.8, 0.5, 0.0, None),
        Landmark(13, -0.1, 0.5, 0.0, 0.9),
    )
    assert np.array_equal(draw_pose(image, landmarks), image)
    assert np.array_equal(draw_pose(image, ()), image)


def test_visible_points_and_connection_are_drawn_on_a_copy():
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    landmarks = (Landmark(11, 0.2, 0.5, 0.0, 0.5), Landmark(12, 0.8, 0.5, 0.0, 0.9))
    drawn = draw_pose(image, landmarks)
    assert drawn[50, 20].any()
    assert drawn[50, 50].any()
    assert drawn[50, 80].any()
    assert not image.any()


def test_lone_visible_point_does_not_draw_connection():
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    landmarks = (Landmark(11, 0.2, 0.5, 0.0, 1.0), Landmark(12, 0.8, 0.5, 0.0, 0.1))
    drawn = draw_pose(image, landmarks)
    assert drawn[50, 20].any()
    assert not drawn[50, 50].any()


def test_joint_overlay_handles_missing_values_and_draws_only_on_preview():
    image = np.zeros((240, 320, 3), dtype=np.uint8)
    features = FeatureExtractor().extract(0, 0, (), 320, 240)
    draw_joint_angles(image, features)
    assert image[:120, :200].max() > 150
    assert not image[-1].any()

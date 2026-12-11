import numpy as np
import pytest

from fitvision.equipment import Box, Detection
from fitvision.tracking import BoxKalman, EquipmentTracker, TrackConfig, assign, box_center


def det(x=10, c=.9, cls=0):
    return Detection(Box(x, 10, x + 20, 30), cls, c)


def test_assignment_gates_invalid_edges_and_hungarian_beats_greedy():
    weights = np.array([[.9, .85], [.8, .1]])
    assert assign(weights, .2, greedy=True) == [(0, 0)]
    assert assign(weights, .2) == [(0, 1), (1, 0)]
    assert assign(np.zeros((3, 2)), .2) == []


def test_byte_low_confidence_recovers_confirmed_tracks_without_spawning():
    tracker = EquipmentTracker()
    assert tracker.update(0, (det(),))[0].state == "tentative"
    confirmed = tracker.update(50, (det(12),))[0]
    assert confirmed.state == "confirmed"
    tracks = tracker.update(110, (det(14, .2), det(100, .2)))
    assert len(tracks) == 1
    assert tracks[0].id == confirmed.id and tracks[0].point.observed
    assert tracker.update(170, (det(14, .9, 1),))[0].state == "lost"
    recovered = tracker.update(230, (det(15),))[0]
    assert recovered.id == confirmed.id and recovered.state == "confirmed"
    assert tracker.update(950, ()) == ()
    assert tracker.terminated[0].state == "terminated"
    assert tracker.update(1000, (det(15),))[0].id > recovered.id


def test_detection_interval_uses_prediction_without_observation():
    tracker = EquipmentTracker(TrackConfig(detection_interval=2, history=2))
    assert tracker.needs_detection(2) and not tracker.needs_detection(1)
    tracker.update(0, (det(),))
    tracker.update(51, None)
    observed = tracker.update(101, (det(12),))[0]
    predicted = tracker.update(135, None)[0]
    assert observed.state == predicted.state == "confirmed"
    assert not predicted.point.observed
    assert len(predicted.trajectory) == 2
    assert predicted.trajectory[0].timestamp_ms == 101
    with pytest.raises(ValueError, match="strictly increasing"):
        tracker.update(135, None)


def test_kalman_prediction_respects_elapsed_seconds():
    model = BoxKalman(det().box)
    model.predict(.2)
    model.update(det(13).box)
    before = box_center(model.box())[0]
    model.predict(.4)
    assert box_center(model.box())[0] > before


def test_false_tentative_track_terminates_at_missed_detection():
    tracker = EquipmentTracker(TrackConfig(mode="greedy"))
    tracker.update(0, (det(),))
    assert tracker.update(30, ()) == ()
    assert tracker.terminated[0].id == 1

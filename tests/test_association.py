from fitvision.association import AssociationConfig, WristAssociator
from fitvision.equipment import Box
from fitvision.pose import Landmark, PoseResult
from fitvision.tracking import Track, TrackPoint


def pose(x=.30, valid=True):
    landmarks = [
        Landmark(11, .32, .28, 0, .95), Landmark(23, .32, .62, 0, .95),
        Landmark(12, .68, .28, 0, .95), Landmark(24, .68, .62, 0, .95),
        Landmark(15, x, .55, 0, .95 if valid else .1),
        Landmark(16, .70, .55, 0, .95),
    ]
    return PoseResult(tuple(landmarks), 0)


def track(i, x, t, cls=0, observed=True, w=16):
    point = TrackPoint(t, Box(x-w/2, 48, x+w/2, 62), observed)
    return Track(i, cls, .95, "confirmed", point, (point,))


def test_association_requires_temporal_evidence_and_handles_two_objects():
    association = WristAssociator(AssociationConfig(hold_ms=80))
    first = association.update(0, pose(), (track(1, 30, 0), track(2, 70, 0)), 100, 100)
    assert all(hand.state == "unknown" for hand in first)
    held = association.update(100, pose(), (track(1, 30, 100), track(2, 70, 100)), 100, 100)
    assert [(hand.state, hand.track_id) for hand in held] == [("held", 1), ("held", 2)]
    assert held[0].relative_wrist == (0., 0.) or abs(held[0].relative_wrist[1]) < 1e-8
    assert held[0].torso_px == 34.


def test_missing_wrist_keeps_identity_then_releases_with_observed_separation():
    association = WristAssociator(AssociationConfig(hold_ms=50, release_ms=60))
    for t in (0, 60):
        association.update(t, pose(), (track(1, 30, t),), 100, 100)
    missing = association.update(100, pose(valid=False), (track(1, 30, 100),), 100, 100)[0]
    assert missing.state == "unknown" and missing.track_id == 1
    recovered = association.update(130, pose(), (track(1, 30, 130),), 100, 100)[0]
    assert recovered.state == "held" and recovered.track_id == 1
    for t in (200, 270):
        result = association.update(t, pose(.1), (track(1, 30, t),), 100, 100)[0]
    assert result.state == "released" and result.track_id is None


def test_both_wrists_can_associate_with_one_barbell():
    association = WristAssociator(AssociationConfig(hold_ms=50))
    association.update(0, pose(), (track(4, 50, 0, cls=1, w=60),), 100, 100)
    held = association.update(70, pose(), (track(4, 50, 70, cls=1, w=60),), 100, 100)
    assert all(hand.track_id == 4 and hand.state == "held" for hand in held)

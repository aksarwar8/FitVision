from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from fitvision.coaching import (CoachingConfig, FeedbackEngine, Finding, MovementCoach, MovementSample,
                                movement_trends, profiles_from_json)
from fitvision.exercises import PROFILES
from fitvision.features import FeatureExtractor
from fitvision.movement_geometry import Measurement, Viewpoint, viewpoint, world_body_frame
from fitvision.movement_phases import PhaseConfig, PhaseObservation, PhaseRecognizer
from fitvision.movenet import decode_keypoints
from fitvision.multi_pose import MultiPersonAnalysis
from fitvision.pose import Landmark, PoseResult
from fitvision.recognition.live import Prediction
from fitvision.tracking import TrackConfig
from fitvision.video import VideoFrame
from fitvision.workout_segments import Timeline, WorkoutSegmenter


def torso(span, quality=.95):
    return {i: (np.array([x, y], dtype=float), quality) for i, x, y in (
        (0, 100, 48), (2, 99, 47), (11, 100 - span / 2, 60), (12, 100 + span / 2, 60),
        (23, 100 - span / 2, 160), (24, 100 + span / 2, 160),
    )}


@pytest.mark.parametrize("span,label", [(22, "side"), (59, "oblique"), (93, "front"), (40, "unknown")])
def test_viewpoint_uses_normalized_torso_span_and_abstains_near_boundary(span, label):
    assert viewpoint(torso(span)).label == label
    points = torso(span)
    points.pop(24)
    assert viewpoint(points).label == "unknown"


def test_front_abstains_when_face_unavailable():
    points = torso(93)
    points.pop(0)
    assert viewpoint(points).label == "unknown"


def test_phase_direction_reversal_pause_and_gap():
    phases = PhaseRecognizer("bicep-curl", 145, PhaseConfig(switch_ms=60))
    observations = [(0, 150, -50), (100, 125, -70), (200, 98, 40), (300, 110, 45),
                    (400, 140, 0), (600, 145, 0), (800, 145, 0), (1000, 145, 0), (1100, 145, 0)]
    labels = [phases.update(t, a, v, .9, "left").label for t, a, v in observations]
    assert labels == ["transition", "concentric", "transition", "eccentric", "transition",
                      "transition", "pause", "pause", "rest"]
    assert phases.update(1700, 130, -30, .9, "right").label == "unknown"
    with pytest.raises(ValueError, match="strictly increase"):
        phases.update(1700, 130, -30, .9)
    assert phases.update(1780, 120, -30, .3).label == "unknown"


def test_segments_require_persistence_and_drop_stale_evidence():
    tracker = WorkoutSegmenter(change_ms=200, stale_ms=300)
    assert tracker.update(0, Prediction(0, "squat", .95, .8), False) == "transition"
    assert tracker.update(200, None, False) == "squat"
    assert tracker.update(340, None, False) == "unknown"
    assert tracker.update(440, Prediction(440, "idle-other", .9, .8), False) == "unknown"
    assert tracker.update(500, None, True) == "transition"
    assert tracker.update(740, None, True) == "rest"


def test_timeline_represents_missing_intervals():
    track = Timeline(max_gap_ms=200)
    track.update(0, "squat", .9)
    track.update(100, "squat", .8)
    track.update(700, "squat", .9)
    assert [(x.start_ms, x.end_ms, x.label) for x in track.result(800)] == [
        (0, 300, "squat"), (300, 700, "unknown"), (700, 800, "squat")]


def test_low_confidence_cooldown_and_duplicate_feedback():
    notifications = []
    engine = FeedbackEngine(CoachingConfig(cooldown_ms=1000), notifications.append)
    finding = Finding("sample", "squat", 0, 200, .9, "review", "side", {"value": 80.}, "Observation.")
    assert not engine.accept(replace(finding, confidence=float("nan")), phase="concentric")
    assert not engine.accept(finding, phase="unknown")
    assert engine.accept(finding, phase="eccentric")
    assert not engine.accept(replace(finding, end_ms=1500), phase="concentric")
    assert engine.accept(replace(finding, end_ms=2400), phase="eccentric")
    assert len(notifications) == len(engine.history) == 2


def test_world_coordinates_are_body_centered_and_missing_without_torso():
    coordinates = {11: (-.5, -1., 0.), 12: (.5, -1., 0.), 23: (-.4, 0., 0.), 24: (.4, 0., 0.),
                   13: (-.5, -1., 1.), 15: (.5, -1., 1.)}
    image = tuple(Landmark(i, .5, .5, 0., .99) for i in coordinates)
    world = tuple(Landmark(i, x + 4, y + 7, z + 10, .99) for i, (x, y, z) in coordinates.items())
    body = world_body_frame(PoseResult(image, 0, world))
    assert body.points[15] == pytest.approx((.5, 1., -1.))
    assert body.angles_deg["left_elbow"] == pytest.approx(90.)
    assert world_body_frame(PoseResult(image, 0, world[1:])) is None


def test_movenet_preserves_common_indices_and_unpads_y():
    output = np.full((1, 1, 17, 3), .5, dtype=np.float32)
    output[0, 0, 0, 0] = .1
    points = decode_keypoints(output, 640, 320, 192, 96, 0, 48, 192)
    assert len(points) == 16 and points[0].index == 2
    assert points[-1] == Landmark(28, .5, .5, 0., .5)
    assert not {29, 30, 31, 32} & {p.index for p in points}


def _person(x):
    return PoseResult(tuple(Landmark(i, x + dx, y, 0., .98) for i, dx, y in (
        (0, 0., .15), (11, -.05, .25), (12, .05, .25), (13, -.08, .38), (14, .08, .38),
        (15, -.06, .48), (16, .06, .48), (23, -.04, .50), (24, .04, .50),
        (25, -.04, .70), (26, .04, .70), (27, -.05, .91), (28, .05, .91))), 0)


def test_people_track_independently_and_recover_after_gap():
    pipeline = MultiPersonAnalysis("squat", track_config=TrackConfig(mode="greedy", confirm_hits=1))
    image = np.zeros((240, 320, 3), dtype=np.uint8)
    for index, poses in enumerate([(_person(.25), _person(.75)), (_person(.75),), (_person(.75), _person(.26))]):
        pipeline.update(VideoFrame(index, index * 100, image), poses)
    assert set(pipeline.report()) == {"1", "2"}
    assert [x["observed"] for x in pipeline.report(1)["1"]["track"]] == [True, False, True]
    assert [row["label"] for row in pipeline.report(1)["1"]["movement"]["exercise_timeline"]] == ["squat", "unknown"]
    assert pipeline.report(2)["2"]["observed_frames"] == 3
    with pytest.raises(ValueError, match="anonymous track"):
        pipeline.report(999)


def test_quality_abstains_with_inadequate_observations():
    phase = MovementCoach()
    extractor = FeatureExtractor()
    for t in (0, 200, 400):
        sample = phase.observe("squat", extractor.extract(t, t, (), 320, 320), PoseResult((), 0), 320, 320)
        assert sample.phase.label == "unknown"
    rep = SimpleNamespace(exercise="squat", repetition=1, start_ms=0, end_ms=400, duration_ms=400,
                          measurement_side="left")
    row = phase.report([rep])["repetitions"][0]
    assert row["status"] == "insufficient-evidence" and row["score"] is None
    assert row["score_components"]["bilateral_symmetry"] is None


def test_quality_components_keep_unavailable_symmetry_separate():
    coach = MovementCoach()
    side = Viewpoint("side", .93, .3, ("sagittal_angle", "torso_inclination"))
    for i, angle in enumerate([155, 144, 108, 70, 75, 103, 144, 155]):
        phase = PhaseObservation(100 * i, "eccentric" if i < 4 else "concentric", .95, angle, 70., "left")
        coach.samples.append(MovementSample("squat", phase, side, None,
                                            {"torso_inclination_deg": Measurement(62., .91)}))
    rep = SimpleNamespace(exercise="squat", repetition=1, start_ms=0, end_ms=700, duration_ms=700,
                          measurement_side="left")
    result = coach.report([rep])["repetitions"][0]
    assert result["status"] == "measured"
    assert result["score_components"] == {"range_of_motion": 100.0, "temporal_consistency": None,
                                          "bilateral_symmetry": None, "form_observations": 80.0,
                                          "measurement_coverage": 100.0}
    assert result["movement_tempo_ms"] == {"concentric": 300, "eccentric": 400, "pause": 0}
    assert result["findings"][0]["code"] == "rep_torso_inclination"


def test_trend_requires_same_view_side_and_six_repetitions():
    sequence = [{"exercise": "squat", "viewpoint": "side", "measurement_side": "left", "status": "measured",
                 "range_deg": value, "duration_ms": 800, "mean_speed_deg_s": 50,
                 "asymmetry_deg": None, "movement_tempo_ms": None} for value in (80, 79, 76, 75, 63, 62)]
    assert not movement_trends(sequence[:-1])
    rows = movement_trends(sequence)
    assert {r["metric"] for r in rows if r["observable_deterioration"]} == {"range_deg"}
    assert not movement_trends(sequence[:-1] + [{**sequence[-1], "viewpoint": "front"}])


def test_profiles_override_matches_exercise_set():
    assert set(profiles_from_json({"squat": {"torso_limit_deg": 42}})) == set(PROFILES)
    assert profiles_from_json({"squat": {"torso_limit_deg": 42}})["squat"].torso_limit_deg == 42
    with pytest.raises(ValueError):
        profiles_from_json({"squat": {"torso_limit_deg": float("nan")}})


def test_segment_scoring_masks_unreviewed_regions_and_matches_once():
    from evaluation.phase8_metrics import segment_metrics
    from fitvision.workout_segments import Interval

    reference = [Interval(100, 400, "squat", 1.), Interval(700, 900, "rest", 1.)]
    prediction = [Interval(0, 250, "squat", .9), Interval(250, 400, "squat", .9),
                  Interval(400, 1000, "rest", .9)]
    result = segment_metrics(reference, prediction)
    assert result["matches"] == 2 and result["predicted_segments"] == 3
    assert result["f1"] == pytest.approx(.8)
    assert result["time_iou_by_label"] == {"squat": 1., "rest": 1.}

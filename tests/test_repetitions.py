import csv
import json
from dataclasses import replace

import numpy as np
import pytest

from fitvision.exercises import PROFILES, load_profile
from fitvision.features import JOINT_TRIPLETS, LANDMARK_COUNT, FrameFeatures, JointMeasurement
from fitvision.pipeline import RunMetrics, process_stream
from fitvision.pose import Landmark, PoseResult
from fitvision.rep_io import repetition_writer, summary_writer
from fitvision.repetitions import Phase, RepCounter
from fitvision.video import VideoFrame


def sample(counter, timestamp, left, right=None, *, left_score=0.95, right_score=0.9):
    angles = {}
    scores = {}
    for side, value, score in (("left", left, left_score), ("right", right, right_score)):
        if value is None:
            continue
        for joint, angle in ((counter.profile.primary_joint, value),
                             (counter.profile.secondary_joint, value / 2)):
            name = f"{side}_{joint}"
            angles[name] = JointMeasurement(angle, angle, None)
            scores.update(dict.fromkeys(JOINT_TRIPLETS[name], score))
    landmarks = tuple(Landmark(index, 0.5, 0.5, 0, score) for index, score in scores.items())
    row = FrameFeatures(timestamp, timestamp, angles, tuple(i in scores for i in range(LANDMARK_COUNT)), {})
    return row, landmarks


def update(counter, timestamp, left, right=None, **scores):
    return counter.update(*sample(counter, timestamp, left, right, **scores))


def curl(**overrides):
    return RepCounter(replace(PROFILES["bicep-curl"], **overrides))


@pytest.mark.parametrize(("exercise", "angles", "start_phase", "far_phase"), [
    ("bicep-curl", [161, 118, 60, 60, 90, 154, 155], Phase.EXTENDED, Phase.FLEXED),
    ("squat", [166, 120, 80, 80, 110, 155, 158], Phase.EXTENDED, Phase.FLEXED),
    ("shoulder-press", [91, 132, 166, 163, 136, 100, 96], Phase.FLEXED, Phase.EXTENDED),
])
def test_complete_cycles_for_all_exercises(exercise, angles, start_phase, far_phase):
    rep = RepCounter(PROFILES[exercise])
    phases = [start_phase, Phase.CONTRACTING, Phase.CONTRACTING, far_phase,
              Phase.RETURNING, Phase.RETURNING, start_phase]
    events = []
    for timestamp, angle, phase in zip([0, 130, 285, 360, 470, 610, 699], angles, phases, strict=True):
        event = update(rep, timestamp, angle)
        assert rep.phase == phase
        if event is not None:
            events.append(event)
    event, = events
    assert (event.start_ms, event.turnover_ms, event.end_ms) == (0, 285, 699)
    assert (event.contraction_ms, event.return_ms) == (285, 414)
    assert event.range_of_motion_deg == max(angles) - min(angles)
    assert event.secondary_min_deg == min(angles) / 2
    assert event.mean_asymmetry_deg is None
    assert event.measurement_coverage == 1


def test_partial_repetitions_and_out_of_order_endpoint_do_not_count():
    rep = curl()
    for timestamp, angle in enumerate([60, 60, 100, 160, 115, 95, 155, 118, 55, 55]):
        assert update(rep, timestamp * 100, angle) is None
    assert rep.phase == Phase.FLEXED
    assert rep.summary().discarded_attempts == 1
    assert rep.summary().unfinished_attempt
    assert rep.repetitions == 0


def test_threshold_oscillation_and_single_frame_spikes_do_not_complete():
    rep = curl()
    readings = [151, 144, 146, 142, 147, 125, 74, 76, 73, 77, 62, 85, 145, 150]
    for i, angle in enumerate(readings):
        assert update(rep, 100 * i, angle) is None
    assert rep.repetitions == 0
    assert rep.phase == Phase.EXTENDED


def test_consecutive_reps_count_once_and_require_confirmed_return():
    rep = curl()
    angles = [162, 118, 53, 54, 100, 153, 141, 153, 155, 156,
              117, 56, 52, 104, 158, 159, 159]
    events = [event for i, angle in enumerate(angles) if (event := update(rep, i * 100, angle))]
    assert [event.repetition for event in events] == [1, 2]
    assert [event.end_ms for event in events] == [800, 1500]


def test_too_short_and_too_small_attempts_are_discarded():
    for rep, step in [(curl(endpoint_hold_ms=0), 50),
                      (curl(min_amplitude_deg=110, endpoint_hold_ms=0), 200)]:
        for i, angle in enumerate([150, 115, 73, 100, 151]):
            assert update(rep, i * step, angle) is None
        assert rep.summary().discarded_attempts == 1


def test_short_occlusion_keeps_side_and_reports_coverage_and_asymmetry():
    rep = curl()
    readings = [(0, 161, 155), (140, 130, 120), (275, 55, 60), (345, 55, 61),
                (410, None, 155), (490, 95, 125), (625, 153, None), (700, 156, 160)]
    events = [event for row in readings if (event := update(rep, *row))]
    event, = events
    assert event.measurement_side == "left"
    assert (event.valid_frames, event.observed_frames) == (7, 8)
    assert event.measurement_coverage == 7 / 8
    assert event.asymmetry_samples == 6
    assert event.mean_asymmetry_deg == pytest.approx((6 + 10 + 5 + 6 + 30 + 4) / 6)


def test_gap_cancels_attempt_and_auto_rearms_on_other_side():
    rep = curl(endpoint_hold_ms=0)
    for timestamp, left, right in [(0, 160, None), (160, 110, 160), (320, 65, 160),
                                   (660, None, 60), (790, None, 162)]:
        assert update(rep, timestamp, left, right) is None
    assert rep.measurement_side == "right"
    for timestamp, angle in [(940, 120), (1100, 60), (1260, 100)]:
        assert update(rep, timestamp, None, angle) is None
    event = update(rep, 1420, None, 156)
    assert event is not None and event.measurement_side == "right"
    assert rep.summary().tracking_resets == 1
    assert rep.summary().discarded_attempts == 1


def test_side_selection_respects_visibility_and_bilateral_requires_both_endpoints():
    automatic = curl(min_visibility=0.7)
    update(automatic, 0, 160, 160, left_score=0.65)
    assert automatic.measurement_side == "right"
    fixed = curl(strategy="left", min_visibility=0.7)
    update(fixed, 0, 160, 160, left_score=0.65)
    assert fixed.phase == Phase.UNKNOWN

    both = curl(strategy="bilateral", endpoint_hold_ms=0)
    for i, (left, right) in enumerate([(160, 152), (110, 115), (40, 100), (None, 65), (160, 160)]):
        assert update(both, i * 160, left, right) is None
    assert both.repetitions == 0
    for i, (left, right) in enumerate([(110, 115), (57, 63), (100, 100), (153, 155)], start=5):
        event = update(both, i * 160, left, right)
    assert event is not None and event.measurement_side == "bilateral"
    assert event.min_angle_deg == 60


def test_missing_during_endpoint_hold_cannot_confirm_that_endpoint():
    rep = curl()
    for i, angle in enumerate([160, 125, 70, None, 70, 105, 155, 156]):
        assert update(rep, 100 * i, angle) is None
    assert rep.repetitions == 0


def test_low_coverage_and_timed_out_attempts_never_complete():
    rep = curl(endpoint_hold_ms=0, min_coverage=0.9)
    for i, angle in enumerate([160, 120, None, 62, None, 100, 155]):
        assert update(rep, 120 * i, angle) is None
    assert rep.summary().discarded_attempts == 1

    rep = curl(endpoint_hold_ms=0, max_duration_ms=600)
    for i, angle in enumerate([160, 120, 62, 62, 62, 62, 110, 155]):
        assert update(rep, 100 * i, angle) is None
    assert rep.summary().discarded_attempts == 1


def test_bad_timestamp_does_not_advance_state_and_summary_handles_empty_session():
    rep = curl()
    assert rep.summary().measurement_coverage is None
    update(rep, 50, 160)
    for timestamp in (50, 0, -1, float("nan")):
        with pytest.raises(ValueError, match="strictly increasing"):
            update(rep, timestamp, 60)
    assert rep.phase == Phase.EXTENDED
    assert rep.summary().observed_frames == 1


def test_json_profile_overrides_are_validated(tmp_path):
    path = tmp_path / "profile.json"
    path.write_text('{"flexion_deg": 83, "strategy": "bilateral"}')
    profile = load_profile("bicep-curl", path, "right")
    assert profile.flexion_deg == 83 and profile.strategy == "right"
    path.write_text('{"extension_deg": "150"}')
    with pytest.raises(ValueError, match="finite numbers"):
        load_profile("bicep-curl", path)
    path.write_text('{"unknown": 1}')
    with pytest.raises(ValueError, match="Invalid profile override"):
        load_profile("bicep-curl", path)


@pytest.mark.parametrize("extension", ["csv", "json"])
def test_pipeline_emits_completed_event_and_writes_summary(extension, tmp_path):
    rep = curl(endpoint_hold_ms=0)
    image = np.zeros((16, 16, 3), dtype=np.uint8)
    samples = {i * 180: sample(rep, i * 180, angle)
               for i, angle in enumerate([165, 120, 55, 105, 155, 120])}

    class Estimator:
        def estimate(self, frame):
            return PoseResult(samples[frame.timestamp_ms][1], 1)

    class Extractor:
        def extract(self, frame_index, timestamp, landmarks, width, height):
            return samples[timestamp][0]

    events = tmp_path / f"reps.{extension}"
    summary = tmp_path / f"summary.{extension}"
    metrics = RunMetrics()
    with repetition_writer(events) as write, summary_writer(summary, rep):
        process_stream(
            [VideoFrame(i, timestamp, image) for i, timestamp in enumerate(samples)],
            Estimator(), lambda *_: True, metrics,
            feature_extractor=Extractor(), rep_counter=rep, consume_rep=write,
        )
    assert metrics.counter_frames == metrics.feature_frames == metrics.frames == 6
    assert metrics.mean_counter_ms is not None
    if extension == "json":
        event, = json.loads(events.read_text())
        totals = json.loads(summary.read_text())
        assert totals["unfinished_attempt"] is True
    else:
        with events.open(newline="") as stream:
            event, = csv.DictReader(stream)
        with summary.open(newline="") as stream:
            totals, = csv.DictReader(stream)
        assert totals["unfinished_attempt"] == "True"
    assert int(totals["repetitions"]) == int(event["repetition"]) == 1
    assert int(event["end_ms"]) == 720
    assert totals["final_phase"] == "contracting"
    with pytest.raises(FileExistsError):
        with repetition_writer(events):
            pytest.fail("Existing exports must be preserved.")

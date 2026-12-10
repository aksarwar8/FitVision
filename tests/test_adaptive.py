import csv
import json
from dataclasses import replace

import pytest

from fitvision.adaptive import AdaptiveConfig, AdaptiveRepCounter, AdaptiveRepEvent, load_adaptive_config
from fitvision.exercises import PROFILES
from fitvision.features import JOINT_TRIPLETS, LANDMARK_COUNT, FrameFeatures, JointMeasurement
from fitvision.pose import Landmark
from fitvision.rep_io import repetition_writer, summary_writer
from fitvision.repetitions import Phase


class Trajectory:
    """Feed two independently observed angle and timestamp series into a counter."""

    def __init__(self, exercise="squat", strategy="auto", config=None):
        self.counter = AdaptiveRepCounter(replace(PROFILES[exercise], strategy=strategy), config)
        self.previous = {}
        self.frames = 0

    def feed(self, timestamp, left=None, right=None, left_score=0.95, right_score=0.85):
        joints, visibility = {}, {}
        profile = self.counter.profile
        for side, angle, score in (("left", left, left_score), ("right", right, right_score)):
            if angle is None:
                self.previous.pop(side, None)
                continue
            previous = self.previous.get(side)
            speed = (angle - previous[1]) * 1000 / (timestamp - previous[0]) if previous else None
            self.previous[side] = (timestamp, angle)
            joint = f"{side}_{profile.primary_joint}"
            joints[joint] = JointMeasurement(angle, angle, speed)
            visibility.update(dict.fromkeys(JOINT_TRIPLETS[joint], score))
        row = FrameFeatures(self.frames, timestamp, joints,
                            tuple(i in visibility for i in range(LANDMARK_COUNT)), {})
        self.frames += 1
        landmarks = tuple(Landmark(i, 0.5, 0.5, 0, score) for i, score in visibility.items())
        return self.counter.update(row, landmarks)


def test_shallow_and_full_cycles_are_distinct_and_keep_observed_boundaries():
    stream = Trajectory()
    angles = [172, 172, 172, 172, 168, 158, 144, 140, 140, 146, 157, 169, 172, 172, 172, 172,
              164, 147, 123, 99, 81, 80, 87, 100, 123, 149, 169, 172, 172, 172, 172]
    times = [0]
    for index in range(1, len(angles)):
        times.append(times[-1] + (71, 113, 84)[index % 3])
    emitted = [(timestamp, event) for timestamp, angle in zip(times, angles, strict=True)
               if (event := stream.feed(timestamp, angle))]
    assert [event.range_target_met for _, event in emitted] == [False, True]
    first, second = [event for _, event in emitted]
    assert first.range_of_motion_deg == 32
    assert (first.start_ms, first.turnover_ms, first.end_ms) == (times[3], times[7], times[13])
    assert first.confirmed_ms == emitted[0][0] > first.end_ms
    assert second.range_of_motion_deg == 92
    assert stream.counter.summary().range_target_repetitions == 1


def test_press_uses_an_increasing_outbound_angle():
    stream = Trajectory("shoulder-press")
    angles = [92, 92, 92, 92, 97, 115, 142, 166, 167, 158, 141, 119, 99, 92, 92, 92, 92]
    events = [event for i, angle in enumerate(angles) if (event := stream.feed(i * 80, angle))]
    event, = events
    assert event.range_target_met
    assert event.turnover_ms == 640


def test_noisy_shallow_partial_and_too_short_motion_do_not_count():
    stream = Trajectory()
    for i, angle in enumerate([172, 172, 172, 172, 169, 166, 168, 166, 171, 172, 172,
                               167, 155, 145, 142, 142, 141, 141]):
        assert stream.feed(i * 80, angle) is None
    assert stream.counter.summary().unfinished_attempt
    fast = Trajectory(config=AdaptiveConfig(onset_hold_ms=20, reversal_hold_ms=20, rest_hold_ms=25))
    for i, angle in enumerate([170, 170, 170, 170, 163, 145, 130, 135, 150, 170, 170, 170]):
        assert fast.feed(i * 35, angle) is None
    assert fast.counter.summary().discarded_attempts == 1


def test_consistent_overlap_allows_a_handoff():
    stream = Trajectory()
    motion = [173, 173, 173, 173, 168, 150, 125, 101, 87, 86, 92, 111, 142, 171, 173, 173, 173, 173]
    events = []
    for i, angle in enumerate(motion):
        # Right side joins before the dropout but has no extension evidence before the peak.
        right = angle + 1 if i >= 4 else None
        left = angle if i < 8 else None
        event = stream.feed(i * 80, left, right)
        if event:
            events.append(event)
    event, = events
    assert event.measurement_side == "left"
    assert event.side_switches == 1
    assert event.measurement_coverage == 1
    # Right independently reaches both targets here at its depth and on the return.
    assert event.range_target_met
    assert stream.counter.summary().side_switches == 1


def test_handoff_cannot_combine_range_targets_from_two_sides():
    stream = Trajectory()
    motion = [155, 155, 155, 155, 150, 139, 124, 114, 109, 100, 110, 123, 140, 153,
              155, 155, 155, 155]
    events = []
    for i, angle in enumerate(motion):
        event = stream.feed(i * 80, angle if i < 8 else None, angle - 8 if i >= 4 else None)
        if event:
            events.append(event)
    event, = events
    assert event.side_switches == 1
    assert event.min_angle_deg <= 95 and event.max_angle_deg >= 148
    assert not event.range_target_met


def test_disagreeing_side_cannot_complete_cycle_after_dropout():
    stream = Trajectory()
    for i, left in enumerate([171, 171, 171, 171, 165, 148, 123, 94, 89, None, None, None, None, None]):
        assert stream.feed(i * 80, left, 175) is None
    assert stream.counter.summary().valid_frames < stream.counter.summary().observed_frames
    assert stream.counter.summary().side_switches == 0
    assert stream.counter.summary().tracking_resets == 1
    assert stream.counter.measurement_side == "right"


def test_low_confidence_and_missing_reversal_do_not_synthesize_a_rep():
    stream = Trajectory(strategy="left")
    for i, angle in enumerate([172, 172, 172, 172, 165, 147, 143, 126, 100, 87, 172, 172, 172, 172]):
        confidence = 0.4 if 7 <= i <= 9 else 0.95
        assert stream.feed(i * 80, angle, 172, left_score=confidence) is None
    assert stream.counter.summary().repetitions == 0
    before_jump = stream.counter.summary().tracking_resets
    # An explicit timestamp jump cancels even if no missing frames were decoded.
    stream.feed(1700, 172)
    assert stream.counter.summary().tracking_resets == before_jump + 1
    assert stream.counter.phase == Phase.UNKNOWN


def test_short_gap_reduces_coverage_and_preserves_a_subsequently_observed_reversal():
    stream = Trajectory(strategy="left")
    readings = [171, 171, 171, 171, 166, 153, None, 121, 101, 91, 86, 91, 103,
                121, 144, 168, 172, 172, 172, 172]
    events = [event for i, angle in enumerate(readings) if (event := stream.feed(i * 80, angle))]
    event, = events
    assert event.observed_frames - event.valid_frames == 1
    assert event.measurement_coverage < 1


def test_configurable_calibration_rejects_rest_outside_reference_band(tmp_path):
    path = tmp_path / "calibration.json"
    path.write_text('{"rest_angle_deg": 165, "min_cycle_amplitude_deg": 29}')
    config = load_adaptive_config("squat", path)
    stream = Trajectory(config=config)
    for i in range(12):
        stream.feed(i * 80, 125)
    assert stream.counter.phase == Phase.UNKNOWN
    assert config.min_cycle_amplitude_deg == 29
    path.write_text('{"onset_speed_deg_s": 5}')
    with pytest.raises(ValueError, match="Onset speed"):
        load_adaptive_config("squat", path)


@pytest.mark.parametrize("suffix", [".csv", ".json"])
def test_adaptive_reports_keep_range_target_and_timing(tmp_path, suffix):
    stream = Trajectory()
    event_file, summary_file = (tmp_path / f"{name}{suffix}" for name in ("reps", "summary"))
    with repetition_writer(event_file, AdaptiveRepEvent) as write, summary_writer(summary_file, stream.counter):
        for i, angle in enumerate([172, 172, 172, 172, 163, 150, 132, 130, 134, 143, 158, 170,
                                   172, 172, 172, 172, 172]):
            event = stream.feed(i * 80, angle)
            if event:
                write(event)
    if suffix == ".csv":
        with event_file.open(newline="") as file:
            row, = csv.DictReader(file)
        with summary_file.open(newline="") as file:
            summary, = csv.DictReader(file)
        assert row["range_target_met"] == "False"
    else:
        row, = json.loads(event_file.read_text())
        summary = json.loads(summary_file.read_text())
        assert row["range_target_met"] is False
    assert int(summary["repetitions"]) == 1
    assert int(summary["range_target_repetitions"]) == 0
    assert int(row["confirmed_ms"]) > int(row["end_ms"])

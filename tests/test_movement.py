from dataclasses import replace

import pytest

from fitvision.association import HandAssociation
from fitvision.movement import MovementFrame, movement_consistency, repetition_movement
from fitvision.repetitions import RepEvent


def repetition(exercise="squat"):
    return RepEvent(exercise, 1, "left", "knee", "hip", 0, 400, 900, 900, 400, 500,
                    70, 170, 100, None, None, None, None, 0, 5, 5, 1.)


def hand(side, y, identity=None):
    index = (1 if side == "left" else 2) if identity is None else identity
    return HandAssociation(side, "held", index, 0, .9, True, center_px=(20, y),
                           relative_hip=(0, y / 50), torso_px=50.)


def test_rep_motion_units_phases_and_symmetry():
    frames = [MovementFrame(t, (hand("left", y), hand("right", y / 2)))
              for t, y in [(0, 0), (150, 8), (400, 20), (640, 10), (900, 0)]]
    reports = repetition_movement(repetition(), frames)
    assert (reports.concentric_ms, reports.eccentric_ms) == (500, 400)
    assert reports.left.net_displacement_px == 0
    assert reports.left.excursion_px == 20
    assert reports.left.amplitude_torso == pytest.approx(.4)
    assert reports.left.mean_speed_px_s == pytest.approx(40 / .9)
    assert reports.amplitude_symmetry == pytest.approx(.5)
    assert reports.equipment_evidence == "supported"
    row = movement_consistency([reports, replace(reports, total_ms=1100)])["squat"]
    assert row["duration_cv"] == .1 and row["equipment_amplitude_cv"] == 0


def test_missing_data_and_large_gap_do_not_create_velocity():
    frames = [MovementFrame(0, (hand("left", 0),)), MovementFrame(900, (hand("left", 40),))]
    result = repetition_movement(repetition("bicep-curl"), frames)
    assert (result.concentric_ms, result.eccentric_ms) == (400, 500)
    assert result.left.mean_speed_px_s is None and result.right.coverage == 0
    assert result.equipment_evidence == "insufficient"

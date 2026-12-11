import numpy as np
import pytest
import torch

from fitvision.association import HandAssociation
from fitvision.recognition.fusion import (
    EQUIPMENT_FEATURES, FUSION_FEATURES, EquipmentFeatures, FusionGRU, run_ablation, validate_paired,
)
from fitvision.recognition.sequence import CausalWindows, FeatureScale, WindowSpec


def test_missing_modalities_remain_distinct_from_observed_absences():
    equipment = EquipmentFeatures()
    assert np.isnan(equipment.row(0, None, ())).all()
    row = equipment.row(50, (), ())
    assert row[:2].tolist() == [0., 0.]
    assert np.isnan(row[2:]).all()
    for t, relative in ((100, (0., .2)), (200, (0., .3))):
        hand = HandAssociation("left", "held", 4, 0, .8, True, relative_hip=relative)
        values = equipment.row(t, (), (hand,))
    assert len(values) == EQUIPMENT_FEATURES
    assert values[2] == 1
    assert values[7] == pytest.approx(1.)


def test_fusion_window_accepts_missing_equipment_and_returns_finite_logits():
    spec = WindowSpec(frames=2, step_ms=50, hop=1)
    buffer = CausalWindows(spec, FUSION_FEATURES)
    row = np.zeros(FUSION_FEATURES, dtype=np.float32)
    row[-EQUIPMENT_FEATURES:] = np.nan
    assert buffer.push(0, row) == []
    window = buffer.push(60, row)[0]
    scaler = FeatureScale.fit(window.values[None])
    encoded = torch.from_numpy(scaler.encode(window.values[None]))
    output = FusionGRU()(encoded)
    assert output.shape == (1, 4) and torch.isfinite(output).all()


def test_paired_subject_and_source_leakage_are_rejected():
    x = np.zeros((12, 2, FUSION_FEATURES), dtype=np.float32)
    labels = np.tile(np.arange(4), 3)
    split = np.repeat(["train", "val", "test"], 4)
    subjects = np.repeat(["person1", "person2", "person3"], 4)
    groups = np.repeat(["group1", "group2", "group3"], 4)
    validate_paired(x, labels, split, subjects, groups)
    groups[-1] = "group1"
    with pytest.raises(ValueError, match="cross paired splits"):
        validate_paired(x, labels, split, subjects, groups)


def test_all_five_ablation_branches_emit_reports_and_checkpoints(tmp_path):
    windows = np.random.default_rng(7).normal(size=(12, 3, FUSION_FEATURES)).astype(np.float32)
    labels = np.tile(np.arange(4), 3)
    splits = np.repeat(["train", "val", "test"], 4)
    subjects = np.repeat(["p1", "p2", "p3"], 4)
    sources = np.repeat(["s1", "s2", "s3"], 4)
    archive = tmp_path / "fixtures.npz"
    np.savez_compressed(archive, windows=windows, labels=labels, splits=splits, subjects=subjects, sources=sources)
    output = tmp_path / "ablation"
    initial_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        report = run_ablation(archive, output, epochs=1)
    finally:
        torch.set_num_threads(initial_threads)
    assert set(report["models"]) == {"pose_logistic", "pose_gru", "pose_cnn", "equipment_logistic", "combined_gru"}
    assert all((output / (name + ".pt")).is_file() for name in report["models"])
    assert (output / "metrics.json").is_file()

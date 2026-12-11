from contextlib import ExitStack

import pytest

from fitvision.equipment import Box, Detection, calibration
from fitvision.equipment.sources import file_digest, write_json
from fitvision.workout_v2 import V2Options, V2Workout


def test_class_matching_counts_duplicate_and_wrong_class():
    exact = Box(0, 0, 20, 20)
    other = Box(55, 10, 75, 20)
    matches = calibration.class_counts(((0, exact), (1, other)),
                                       (Detection(exact, 0, .9), Detection(exact, 0, .8),
                                        Detection(other, 0, .7)))
    assert matches == [[1, 2, 0], [0, 0, 1]]


def test_test_runner_requires_and_uses_frozen_validation(tmp_path, monkeypatch):
    manifest = tmp_path / "manifest.json"
    manifest.write_text("[]", encoding="utf-8")
    model = tmp_path / "model.onnx"
    model.write_bytes(b"checkpoint")
    selection = tmp_path / "selection.json"
    record = {"split": "val", "manifest_sha256": file_digest(manifest),
              "model_sha256": file_digest(model), "input_size": 320, "backend": "ort", "threads": 2,
              "chosen": {"confidence": .05, "nms": .30}}
    write_json(selection, record)
    monkeypatch.setattr(calibration, "evaluate", lambda *args, **kwargs: kwargs)
    assert calibration.test_frozen(tmp_path, model, selection, tmp_path / "out") == {
        "split": "test", "size": 320, "confidence": .05, "nms": .30, "backend": "ort", "threads": 2,
    }
    model.write_bytes(b"different")
    with pytest.raises(ValueError, match="frozen dataset and model"):
        calibration.test_frozen(tmp_path, model, selection, tmp_path / "out")


def test_dashboard_rejects_mismatched_frozen_runtime(tmp_path):
    model = tmp_path / "model.onnx"
    model.write_bytes(b"checkpoint")
    selection = tmp_path / "selection.json"
    write_json(selection, {"split": "val", "model_sha256": file_digest(model),
                           "input_size": 320, "backend": "ort", "threads": 2,
                           "chosen": {"confidence": .05, "nms": .30}})
    workout = V2Workout(V2Options(equipment_model=model, equipment_selection=selection,
                                 model_size=320, backend="ort", runtime_threads=1))
    with ExitStack() as stack, pytest.raises(ValueError, match="runtime settings"):
        workout.open(stack)

import hashlib
from contextlib import contextmanager
from io import BytesIO

import cv2
import numpy as np
import pytest

from fitvision.equipment import Box, Detection, draw_detections
from fitvision.equipment import __main__ as equipment_cli
from fitvision.equipment.dataset import audit, class_id, convert, parse_yolo, to_yolo
from fitvision.equipment.detector import DetectionConfig, postprocess, preprocess
from fitvision.equipment.evaluation import match_errors
from fitvision.equipment.sources import (
    SPLITS, assign_groups, download_mmfit, extract_frames, file_digest, plan_sources, read_json, write_json,
)
from fitvision.equipment.training import stage_training
from fitvision.video import VideoFrame


def test_class_mapping_and_coordinate_round_trip():
    assert class_id(" Dumb-Bell ") == 0
    assert class_id("BARBELLS") == 1
    with pytest.raises(ValueError, match="explicit mapping"):
        class_id("dumbbell rack")
    box = Box(0, 10, 200, 80)
    normalized = to_yolo(box, 200, 100)
    assert normalized == pytest.approx((.5, .45, 1, .7))
    cls, restored = parse_yolo("1 " + " ".join(map(str, normalized)), 200, 100)
    assert cls == 1
    assert restored.xyxy == pytest.approx(box.xyxy)


@pytest.mark.parametrize("line", [
    "2 .5 .5 .1 .1", "0 .5 .5 .1", "0 nan .5 .1 .1", "1 .99 .5 .5 .5",
    "1 .25 .5 0 .2", "1 .25 .5 -.2 .2", "0 .1 .1 1.01 .1",
])
def test_invalid_yolo_labels(line):
    with pytest.raises(ValueError):
        parse_yolo(line, 200, 100)


def test_detection_schema_validation():
    with pytest.raises(ValueError):
        Box(2, 0, 1, 4)
    with pytest.raises(ValueError):
        Box(0, 0, 1, float("inf"))
    with pytest.raises(ValueError):
        to_yolo(Box(0, 0, 20, 30), 20, 29)
    box = Box(0, 0, 2, 2)
    assert Detection(box, 0, .4).label == "dumbbell"
    assert Detection(box, 1, .5).label == "barbell"
    for invalid in (2, -1, True):
        with pytest.raises(ValueError):
            Detection(box, invalid, .5)
    with pytest.raises(ValueError):
        Detection(box, 0, float("nan"))
    with pytest.raises(ValueError):
        DetectionConfig(nms_iou=0)


def test_letterbox_and_optional_overlay():
    image = np.full((16, 32, 3), (5, 10, 20), dtype=np.uint8)
    tensor, ratio = preprocess(image, 64)
    assert (tensor.shape, tensor.dtype, ratio) == ((1, 3, 64, 64), np.float32, 2)
    assert tensor[0, :, 5, 5].tolist() == [5, 10, 20]
    assert tensor[0, :, 60, 5].tolist() == [114, 114, 114]
    original = image.copy()
    annotated = draw_detections(image, [Detection(Box(4, 3, 14, 10), 0, .9)])
    assert np.array_equal(original, image)
    assert not np.array_equal(annotated, image)
    for invalid in (image[0], image.astype(float), image[:0], None):
        with pytest.raises(ValueError, match="BGR uint8"):
            preprocess(invalid, 64)
    with pytest.raises(ValueError, match="multiple of 32"):
        preprocess(image, 63)


def test_postprocess_class_aware_nms_score_and_clip():
    outputs = np.array([[
        [18, 20, 40, 24, .9, .9, .1],
        [18, 20, 39, 24, .8, .9, .1],
        [18, 20, 39, 24, .8, .1, .9],
        [80, 110, 20, 10, .9, .9, .1],
        [30, 28, 10, 10, .2, .9, .1],
        [30, 28, 10, float("nan"), .9, .9, .1],
        [30, 28, 10, 10, 2., .9, .1],
    ]])
    detections = postprocess(outputs, 120, 50, 2, DetectionConfig())
    assert [d.class_id for d in detections] == [0, 1]
    assert detections[0].box.xyxy == pytest.approx((0, 4, 19, 16))
    assert detections[0].confidence == pytest.approx(.81)
    assert postprocess(outputs[:, :0], 120, 50, 2, DetectionConfig()) == ()
    with pytest.raises(ValueError, match="decoded YOLOX"):
        postprocess(outputs[0], 120, 50, 2, DetectionConfig())


def test_plan_groups_before_extraction(tmp_path):
    rows = []
    for i in range(4):
        path = tmp_path / f"video{i}.avi"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 5, (32, 32))
        assert writer.isOpened()
        for sample in range(3):
            writer.write(np.full((32, 32, 3), (i * 40, i * 30, sample * 50), dtype=np.uint8))
        writer.release()
        rows.append({"source_id": f"vid{i}", "group": f"g{min(i, 2)}", "video": path.name,
                     "license": "fixture", "provenance": "generated in test"})
    inventory = tmp_path / "inventory.json"
    plan = tmp_path / "plan.json"
    write_json(inventory, rows)
    plan_sources(inventory, plan, 7)
    output = tmp_path / "frames"
    extract_frames(plan, output, 200)
    records = read_json(output / "frames.json")
    assert len(records) == 12
    assert {r["split"] for r in records} == set(SPLITS)
    assert len({r["split"] for r in records if r["group"] == "g2"}) == 1
    assert assign_groups({"a", "b", "c"}, 7) == assign_groups({"c", "b", "a"}, 7)
    for row, split in zip(rows, ("train", "val", "test", "train")):
        row["split"] = split
    write_json(tmp_path / "bad.json", rows)
    with pytest.raises(ValueError, match="crosses dataset splits"):
        plan_sources(tmp_path / "bad.json", tmp_path / "bad-plan.json", 7)


def _write_coco_fixture(base, *, duplicate=False, wrong_dimensions=False):
    rng = np.random.default_rng(26)
    source = np.repeat(np.arange(64, dtype=np.uint8)[None, :, None] * 3, 32, 0)
    source = np.repeat(source, 3, 2)
    frames = base / "frames"
    annotation = base / "annotations"
    annotation.mkdir()
    rows = []
    for i, split in enumerate(SPLITS):
        (frames / split).mkdir(parents=True)
        name = f"src{i}.png"
        image = source if duplicate else source + rng.integers(0, 10, source.shape, dtype=np.uint8)
        assert cv2.imwrite(str(frames / split / name), image)
        rows.append({"name": name, "source_id": f"source{i}", "group": f"g{i}", "split": split,
                     "video_sha256": hashlib.sha256(name.encode()).hexdigest(),
                     "license": "fixture", "provenance": "generated in test"})
        write_json(annotation / f"instances_{split}.json", {
            "images": [{"id": 1, "file_name": name, "width": 65 if wrong_dimensions else 64, "height": 32}],
            "categories": [{"id": 17, "name": "Dumbbells"}, {"id": 4, "name": "Barbell"}],
            "annotations": [{"id": 1, "image_id": 1, "category_id": 17, "bbox": [0, 0, 12, 5]},
                            {"id": 2, "image_id": 1, "category_id": 4, "bbox": [30, 8, 34, 6]}],
        })
    write_json(frames / "frames.json", rows)
    return frames, annotation


def test_coco_conversion_audit_and_training_stage(tmp_path):
    frames, annotation = _write_coco_fixture(tmp_path)
    dataset, report_dir = tmp_path / "dataset", tmp_path / "audit"
    convert(frames, annotation, dataset)
    report = audit(dataset, report_dir, 1, 7)
    assert report["cross_split_near_pairs"] == 3
    for split in SPLITS:
        assert report["splits"][split]["boxes"] == {"dumbbell": 1, "barbell": 1}
    assert len(list(report_dir.glob("*.png"))) == 3
    review = tmp_path / "review.json"
    stats = report_dir / "stats.json"
    write_json(review, {"manifest_sha256": report["manifest_sha256"], "stats_sha256": file_digest(stats),
                        "approved": True, "review_notes": "Synthetic fixtures for plumbing only."})
    package = tmp_path / "training"
    stage_training(dataset, stats, review, package)
    assert sorted(p.name for p in (package / "images").iterdir()) == ["train", "val"]
    label = dataset / "labels/train/src0.txt"
    label.write_text("1 .5 .5 .2 .2")
    with pytest.raises(ValueError, match="changed since conversion"):
        audit(dataset, tmp_path / "bad-audit", 0, 7)


def test_coco_dimension_mismatch(tmp_path):
    frames, annotation = _write_coco_fixture(tmp_path, wrong_dimensions=True)
    with pytest.raises(ValueError, match="COCO dimensions"):
        convert(frames, annotation, tmp_path / "dataset")


def test_excluding_a_frame_requires_an_explicit_reason(tmp_path):
    frames, annotation = _write_coco_fixture(tmp_path)
    coco_path = annotation / "instances_train.json"
    coco_path.unlink()
    write_json(coco_path, {"images": [], "categories": [], "annotations": []})
    with pytest.raises(ValueError, match="exactly match"):
        convert(frames, annotation, tmp_path / "invalid")
    exclusions = tmp_path / "exclusions.json"
    write_json(exclusions, {"src0.png": "Ambiguous occlusion"})
    convert(frames, annotation, tmp_path / "dataset", exclude_path=exclusions)
    assert read_json(tmp_path / "dataset/excluded_frames.json") == read_json(exclusions)


def test_duplicate_images_fail_audit(tmp_path):
    frames, annotation = _write_coco_fixture(tmp_path, duplicate=True)
    dataset = tmp_path / "dataset"
    convert(frames, annotation, dataset)
    with pytest.raises(ValueError, match="Exact duplicate"):
        audit(dataset, tmp_path / "audit", 0, 7)


def test_confusion_matching_reports_wrong_class_and_background():
    target = Box(0, 0, 10, 10)
    missed = Box(50, 80, 60, 90)
    false = Box(20, 20, 25, 25)
    ground_truth = ((0, target), (1, missed))
    predictions = (Detection(target, 1, .9), Detection(false, 0, .8))
    assert match_errors(ground_truth, predictions, .5) == ([(0, 0)], [1], [1])


def test_download_requires_publisher_checksum(tmp_path, monkeypatch):
    payload = b"simulated RGB recording"

    def download(url, timeout):
        assert url.endswith("/w00_rgb.mp4?download=1")
        return BytesIO(payload)

    monkeypatch.setattr("fitvision.equipment.sources.urllib.request.urlopen", download)
    output = tmp_path / "recording.mp4"
    with pytest.raises(ValueError, match="checksum mismatch"):
        download_mmfit("w00", "0" * 32, output)
    assert list(tmp_path.iterdir()) == []
    download_mmfit("w00", hashlib.md5(payload).hexdigest(), output)
    assert output.read_bytes() == payload
    with pytest.raises(FileExistsError):
        download_mmfit("w00", hashlib.md5(payload).hexdigest(), output)


def test_camera_entrypoint_emits_timestamped_detections(tmp_path, monkeypatch):
    class Camera:
        def frames(self):
            for i in range(3):
                yield VideoFrame(i, 40 * i, np.zeros((16, 32, 3), dtype=np.uint8))

    @contextmanager
    def open_camera(source):
        assert source == 0
        yield Camera()

    class FakeDetector:
        def __init__(self, model, size, config, *, backend, threads):
            assert config.confidence == .4

        def detect(self, bgr):
            return (Detection(Box(0, 0, 4, 7), 1, .9),)

    monkeypatch.setattr(equipment_cli, "OpenCVSource", open_camera)
    monkeypatch.setattr(equipment_cli, "YoloXDetector", FakeDetector)
    output = tmp_path / "records.jsonl"
    assert equipment_cli.main([
        "detect", "equipment.onnx", "--camera", "0", "--max-frames", "2",
        "--no-display", "--confidence", ".4", "--jsonl", str(output),
    ]) == 0
    lines = output.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert '"timestamp_ms": 40' in lines[1]
    assert '"label": "barbell"' in lines[1]

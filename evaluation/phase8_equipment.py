"""Package unlabelled equipment assets and measure resolution on validation only."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import re
from zipfile import ZIP_DEFLATED, ZipFile

from fitvision.equipment import CLASSES, DetectionConfig, YoloXDetector
from fitvision.equipment.calibration import calibrate
from fitvision.equipment.dataset import dataset_rows, samples
from fitvision.equipment.evaluation import evaluate
from fitvision.equipment.sources import file_digest, write_json


def annotation_packets(archive: Path, output: Path):
    """Group existing candidates by provenance and keep acceptance fields blank."""
    with ZipFile(archive) as source:
        records = json.loads(source.read("frames.json"))
        groups = defaultdict(list)
        names = set()
        for row in records:
            name, group = row["name"], row["group"]
            if (row["split"] != "train" or not re.fullmatch(r"[a-z0-9-]+", group)
                    or not re.fullmatch(r"[a-z0-9_-]+\.png", name) or name in names):
                raise ValueError("Annotation handoff requires unique, training-only source-grouped PNGs.")
            names.add(name)
            groups[group].append(row)
        output.mkdir(parents=True, exist_ok=False)
        with (output / "review.csv").open("x", encoding="utf-8", newline="") as stream:
            fields = ("name", "group", "source_id", "timestamp_ms", "license", "creator", "provenance",
                      "review_status", "second_reviewer", "difficulty", "notes")
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            for group, rows in sorted(groups.items()):
                with ZipFile(output / f"{group}.zip", "x", ZIP_DEFLATED) as packet:
                    for row in sorted(rows, key=lambda item: item["name"]):
                        name = row["name"]
                        packet.writestr(name, source.read(f"images/{name}"))
                        writer.writerow(row)
        write_json(output / "packet-summary.json", {"source_archive_sha256": file_digest(archive),
                                                     "groups": {g: len(rows) for g, rows in sorted(groups.items())},
                                                     "candidate_images": len(records), "accepted_images": 0,
                                                     "accepted_boxes": 0})


def validation_experiment(root: Path, checkpoint: Path, output: Path, sizes, threads):
    from libreyolo import LibreYOLO

    output.mkdir(parents=True, exist_ok=False)
    data = dataset_rows(root)
    training_groups = defaultdict(Counter)
    model = LibreYOLO(str(checkpoint.resolve()), device="cpu")
    runs = []
    for size in sizes:
        target = output / f"equipment-{size}.onnx"
        model.export(format="onnx", output_path=str(target.resolve()), imgsz=size, batch=1,
                     dynamic=False, simplify=False, opset=13, device="cpu")
        selection = calibrate(root, target, output / f"selection-{size}.json",
                              size=size, backend="ort", threads=threads)
        chosen = selection["chosen"]
        validation = evaluate(root, target, output / f"validation-{size}", split="val", size=size,
                              backend="ort", threads=threads, confidence=chosen["confidence"], nms=chosen["nms"])
        runs.append({"size": size, "selection": chosen, "validation": validation})
    # Hard negatives are reviewed training backgrounds, never validation or test frames.
    model_path = output / f"equipment-{sizes[0]}.onnx"
    detector = YoloXDetector(model_path, sizes[0], DetectionConfig(.15, .30), backend="ort", threads=threads)
    mined = []
    for sample in samples(root, data, "train"):
        group = sample.row["group"]
        h, w = sample.image.shape[:2]
        if not sample.labels:
            training_groups[group]["reviewed_negative_images"] += 1
            predictions = detector.detect(sample.image)
            if predictions:
                mined.append({"name": sample.path.name, "group": group, "false_positive_boxes": len(predictions),
                              "highest_score": max(row.confidence for row in predictions)})
        for i, box in sample.labels:
            _, _, width, height = box.xywh
            scale = "under_1pct" if width * height / (w * h) < .01 else "at_least_1pct"
            training_groups[group][f"{CLASSES[i]}/{scale}"] += 1
    write_json(output / "summary.json", {"checkpoint_sha256": file_digest(checkpoint), "split": "val",
                                         "training_groups": training_groups, "runs": runs,
                                         "training_hard_negatives": sorted(mined, key=lambda x: -x["highest_score"])})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    pack = sub.add_parser("cvat")
    pack.add_argument("archive", type=Path)
    pack.add_argument("output", type=Path)
    validate = sub.add_parser("validation")
    validate.add_argument("data", type=Path)
    validate.add_argument("checkpoint", type=Path)
    validate.add_argument("output", type=Path)
    validate.add_argument("--sizes", nargs="+", type=int, default=[320, 416, 512])
    validate.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.command == "cvat":
        annotation_packets(args.archive, args.output)
    else:
        validation_experiment(args.data, args.checkpoint, args.output, args.sizes, args.threads)


if __name__ == "__main__":
    main()

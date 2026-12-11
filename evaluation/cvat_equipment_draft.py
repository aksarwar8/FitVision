"""Generate optional COCO proposals for a CVAT reviewer on training frames only."""

import argparse
from pathlib import Path

from fitvision.equipment.dataset import read_image
from fitvision.equipment.detector import CLASSES, DetectionConfig, YoloXDetector
from fitvision.equipment.sources import file_digest, read_json, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frames", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--size", type=int, default=320)
    parser.add_argument("--confidence", type=float, default=.15)
    args = parser.parse_args()
    source = read_json(args.frames / "frames.json")
    train = sorted((row for row in source if row["split"] == "train"), key=lambda row: row["name"])
    if not train:
        raise ValueError("No training frames in the extractor manifest.")
    detector = YoloXDetector(args.model, args.size, DetectionConfig(args.confidence))
    images, proposals = [], []
    for i, row in enumerate(train, 1):
        name = row["name"]
        if Path(name).name != name or "/" in name or "\\" in name:
            raise ValueError("Frame names must be flat.")
        image = read_image(args.frames / "train" / name)
        h, w = image.shape[:2]
        images.append({"id": i, "width": w, "height": h, "file_name": name})
        for item in detector.detect(image):
            x, y, width, height = item.box.xywh
            proposals.append({"id": len(proposals) + 1, "image_id": i,
                              "category_id": item.class_id + 1, "iscrowd": 0,
                              "bbox": [x, y, width, height], "area": width * height,
                              "score": item.confidence, "segmentation": []})
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "instances_train_DRAFT.json", {
        "info": {"description": "Model proposals only. Human review required.",
                 "model_sha256": file_digest(args.model)},
        "images": images, "annotations": proposals,
        "categories": [{"id": i, "name": label} for i, label in enumerate(CLASSES, 1)],
    })


if __name__ == "__main__":
    main()

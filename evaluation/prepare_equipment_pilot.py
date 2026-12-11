"""Replay reviewed media and manual boxes into FitVision's CVAT/YOLO workflow."""

import argparse
import hashlib
import re
from collections import defaultdict
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import Request, urlopen

import cv2

from fitvision.equipment.dataset import convert
from fitvision.equipment.detector import CLASSES, Box
from fitvision.equipment.sources import SPLITS, check_groups, file_digest, read_json, write_json
from fitvision.video import OpenCVSource


def ensure_source(item: dict, root: Path) -> Path:
    path = root / item["path"]
    if not path.is_file() and item.get("url"):
        if urlparse(item["url"]).scheme != "https":
            raise ValueError("Public source URL must be HTTPS.")
        path.parent.mkdir(parents=True, exist_ok=True)
        request = Request(item["url"], headers={"User-Agent": "FitVision/2.0 (github.com/aksarwar8/FitVision)"})
        with urlopen(request, timeout=45) as stream:
            contents = stream.read()
        if hashlib.sha256(contents).hexdigest() != item["sha256"]:
            raise ValueError(f"Downloaded source hash mismatch: {path}")
        with path.open("xb") as stream:
            stream.write(contents)
    if file_digest(path) != item["sha256"]:
        raise ValueError(f"Source changed since annotation: {path}")
    return path


def frame_images(item: dict, path: Path):
    targets = {row["frame"]: row for row in item["frames"]}
    if len(targets) != len(item["frames"]) or not targets:
        raise ValueError("Reviewed frame indices must be unique and nonempty.")
    if item["kind"] == "image":
        if set(targets) != {0}:
            raise ValueError("A still image has exactly frame 0.")
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Cannot decode {path}")
        yield targets.pop(0), 0, image
    elif item["kind"] == "video":
        with OpenCVSource(path) as source:
            for frame in source.frames():
                if frame.index in targets:
                    yield targets.pop(frame.index), frame.timestamp_ms, frame.bgr
                    if not targets:
                        break
    else:
        raise ValueError(f"Unknown source kind: {item['kind']}")
    if targets:
        raise ValueError(f"Unresolved frame indices in {path}: {sorted(targets)}")


def prepare(document: dict, root: Path, output: Path, *, frames_only: bool = False) -> None:
    vision_classes = CLASSES
    items = [{**item, "video_sha256": item["sha256"]} for item in document["sources"]]
    check_groups(items)
    if len({item["source_id"] for item in items}) != len(items):
        raise ValueError("Source IDs must be unique.")
    seen_media = set()
    for item in items:
        if not all(item[key].strip() for key in ("source_id", "group", "license", "creator", "provenance")):
            raise ValueError("Every accepted source needs a full rights and creator record.")
        if item["sha256"] in seen_media:
            raise ValueError("Duplicate source content must share one inventory row.")
        if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", item["source_id"]):
            raise ValueError(f"Invalid equipment source ID: {item['source_id']}")
        if not frames_only and any("boxes" not in frame for frame in item["frames"]):
            raise ValueError("Every converted frame must have explicitly reviewed boxes or an empty negative label.")
        seen_media.add(item["sha256"])

    frames, annotations = output / "frames", output / "coco"
    for split in SPLITS:
        (frames / split).mkdir(parents=True, exist_ok=False)
    annotations.mkdir()
    by_split = defaultdict(lambda: {"images": [], "annotations": [],
                                   "categories": [{"id": i, "name": name} for i, name in enumerate(vision_classes)]})
    records = []
    for item in items:
        split = item["split"]
        path = ensure_source(item, root)
        for label, timestamp, frame in frame_images(item, path):
            name = f"{item['source_id']}__{label['frame']:08d}.png"
            target = frames / split / name
            native_h, native_w = frame.shape[:2]
            shrink = min(1., 960 / max(native_h, native_w))
            if shrink < 1:
                frame = cv2.resize(frame, (round(native_w * shrink), round(native_h * shrink)),
                                   interpolation=cv2.INTER_AREA)
            if not cv2.imwrite(str(target), frame):
                raise OSError(f"Could not write {target}")
            h, w = frame.shape[:2]
            batch = by_split[split]
            image_id = len(batch["images"]) + 1
            batch["images"].append({"id": image_id, "file_name": name, "width": w, "height": h})
            for kind, x1, y1, x2, y2 in label.get("boxes", ()):
                bounded = Box(x1, y1, x2, y2)
                if bounded.x2 > document["review_width"] or bounded.y2 > document["review_height"]:
                    raise ValueError(f"Review coordinates outside image: {name}")
                sx, sy = w / document["review_width"], h / document["review_height"]
                batch["annotations"].append({"id": len(batch["annotations"]) + 1, "image_id": image_id,
                                             "category_id": vision_classes.index(kind),
                                             "bbox": [x1 * sx, y1 * sy, (x2 - x1) * sx, (y2 - y1) * sy], "iscrowd": 0})
            records.append({"name": name, "frame": label["frame"], "timestamp_ms": timestamp,
                            **{key: item[key] for key in (
                                "source_id", "split", "group", "license", "provenance", "creator", "video_sha256"
                            )}})
    write_json(frames / "frames.json", records)
    for split in SPLITS:
        write_json(annotations / f"instances_{split}.json", by_split[split])
    if not frames_only:
        convert(frames, annotations, output / "yolo")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inventory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--frames-only", action="store_true", help="Stage source frames for CVAT")
    args = parser.parse_args()
    prepare(read_json(args.inventory), args.root, args.output, frames_only=args.frames_only)


if __name__ == "__main__":
    main()

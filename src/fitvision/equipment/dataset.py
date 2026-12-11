"""Convert CVAT COCO boxes to YOLO and audit the grouped corpus."""

import hashlib
import json
import random
import shutil
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from math import isfinite
from pathlib import Path

import cv2
import numpy as np

from .detector import CLASSES, Box, draw_box
from .sources import SPLITS, check_groups, file_digest, read_json, write_json

ALIASES = {"dumbbell": 0, "dumbbells": 0, "dumb-bell": 0,
           "barbell": 1, "barbells": 1, "bar-bell": 1}


def class_id(name: str) -> int:
    try:
        return ALIASES[name.strip().casefold().replace("_", "-").replace(" ", "-")]
    except KeyError as error:
        raise ValueError(f"Unknown class {name!r}. Supply an explicit mapping or exclusion.") from error


def to_yolo(box: Box, width: int, height: int) -> tuple[float, float, float, float]:
    x, y, w, h = box.xywh
    if box.x2 > width or box.y2 > height:
        raise ValueError("Bounding box exceeds image dimensions.")
    return (x + w / 2) / width, (y + h / 2) / height, w / width, h / height


def parse_yolo(line: str, width: int, height: int) -> tuple[int, Box]:
    tokens = line.split()
    if len(tokens) != 5 or tokens[0] not in ("0", "1"):
        raise ValueError("Expected class 0 or 1 followed by normalized cx cy w h.")
    x, y, w, h = map(float, tokens[1:])
    if not all(isfinite(v) and 0 <= v <= 1 for v in (x, y, w, h)) or not w or not h:
        raise ValueError("Invalid normalized YOLO coordinates.")
    x1, y1, x2, y2 = x - w / 2, y - h / 2, x + w / 2, y + h / 2
    if min(x1, y1) < -1e-9 or max(x2, y2) > 1 + 1e-9:
        raise ValueError("Bounding box exceeds image dimensions.")
    return int(tokens[0]), Box(max(0, x1) * width, max(0, y1) * height,
                               min(1, x2) * width, min(1, y2) * height)


def read_image(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise ValueError(f"Could not decode image: {path}")
    return image


def _index(rows: list[dict], key: str) -> dict:
    indexed = {row[key]: row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError(f"Duplicate {key} in dataset manifest or COCO export.")
    return indexed


def convert(frames: Path, annotations: Path, output: Path, mapping_path: Path | None = None,
            exclude_path: Path | None = None) -> None:
    """Use split-specific COCO exports and the original extraction manifest."""
    records = read_json(frames / "frames.json")
    source_names = _index(records, "name")
    check_groups(records)
    excluded = read_json(exclude_path) if exclude_path else {}
    if not isinstance(excluded, dict) or any(
        name not in source_names or not isinstance(reason, str) or not reason.strip()
        for name, reason in excluded.items()
    ):
        raise ValueError("Exclusions must map extracted frame names to reasons.")
    records = [row for row in records if row["name"] not in excluded]
    mapping = read_json(mapping_path) if mapping_path else {}
    if any(value not in (*CLASSES, None) for value in mapping.values()):
        raise ValueError("Mapping values must be 'dumbbell', 'barbell' or null.")
    prepared = []
    for split in SPLITS:
        coco = read_json(annotations / f"instances_{split}.json")
        coco_images = [{**image, "file_name": image["file_name"].replace("\\", "/").rsplit("/", 1)[-1]}
                       for image in coco["images"]]
        images = _index(coco_images, "id")
        sources = {row["name"]: row for row in records if row["split"] == split}
        names = _index(coco_images, "file_name")
        if sources.keys() != names.keys():
            raise ValueError(f"{split}: COCO image names must exactly match frames.json.")
        classes = {}
        for key, category in _index(coco["categories"], "id").items():
            original = category["name"]
            target = mapping.get(original, original)
            classes[key] = class_id(target) if target is not None else None
        lines = defaultdict(set)
        for ann in _index(coco["annotations"], "id").values():
            image = images[ann["image_id"]]
            cls = classes[ann["category_id"]]
            if cls is None:
                continue
            if ann.get("iscrowd", 0):
                raise ValueError("Equipment boxes must describe individual instances.")
            x, y, w, h = map(float, ann["bbox"])
            coordinates = to_yolo(Box(x, y, x + w, y + h), image["width"], image["height"])
            line = " ".join((str(cls), *(format(value, ".16g") for value in coordinates)))
            if line in lines[image["id"]]:
                raise ValueError(f"Duplicate box for {image['file_name']}")
            lines[image["id"]].add(line)
        for name, source in sorted(sources.items()):
            if Path(name).name != name or "/" in name or "\\" in name or not name.endswith(".png"):
                raise ValueError(f"Expected a flat extracted PNG name: {name}")
            path = frames / split / name
            h, w = read_image(path).shape[:2]
            image = names[name]
            if (w, h) != (image["width"], image["height"]):
                raise ValueError(f"COCO dimensions differ from decoded pixels: {name}")
            if "review_negative" in source and source["review_negative"] != (not lines[image["id"]]):
                raise ValueError(f"CVAT boxes disagree with reviewed negative status: {name}")
            prepared.append((source, path, sorted(lines[image["id"]])))
    output.mkdir(parents=True, exist_ok=False)
    for split in SPLITS:
        for kind in ("images", "labels"):
            (output / kind / split).mkdir(parents=True)
    manifest = []
    for row, original, labels in prepared:
        image = output / "images" / row["split"] / original.name
        label = output / "labels" / row["split"] / (original.stem + ".txt")
        shutil.copyfile(original, image)
        label.write_text("".join(line + "\n" for line in labels), encoding="utf-8", newline="\n")
        manifest.append({**row, "image_sha256": file_digest(image), "label_sha256": file_digest(label)})
    write_json(output / "manifest.json", manifest)
    if excluded:
        write_json(output / "excluded_frames.json", excluded)


@dataclass(slots=True)
class Sample:
    row: dict
    path: Path
    image: np.ndarray
    labels: tuple[tuple[int, Box], ...]


def dataset_rows(root: Path) -> list[dict]:
    rows = read_json(root / "manifest.json")
    _index(rows, "name")
    check_groups(rows)
    for row in rows:
        name = row["name"]
        if (not name.endswith(".png") or Path(name).name != name
                or "/" in name or "\\" in name or ":" in name):
            raise ValueError(f"Invalid image name: {name}")
        if not row["license"].strip() or not row["provenance"].strip():
            raise ValueError(f"Missing rights or provenance for {name}.")
    return rows


def samples(root: Path, rows: list[dict], split: str) -> Iterator[Sample]:
    names = {row["name"]: row for row in rows if row["split"] == split}
    image_dir, label_dir = root / "images" / split, root / "labels" / split
    expected_labels = {Path(name).stem + ".txt" for name in names}
    if (not names or {path.name for path in image_dir.iterdir()} != names.keys()
            or {path.name for path in label_dir.iterdir()} != expected_labels):
        raise ValueError(f"{split} files do not agree with the manifest.")
    for name, row in sorted(names.items()):
        path = image_dir / name
        label = label_dir / (path.stem + ".txt")
        if file_digest(path) != row["image_sha256"] or file_digest(label) != row["label_sha256"]:
            raise ValueError(f"Image or label changed since conversion: {name}")
        image = read_image(path)
        h, w = image.shape[:2]
        try:
            labels = tuple(parse_yolo(line, w, h) for line in label.read_text().splitlines() if line.strip())
        except ValueError as error:
            raise ValueError(f"{label}: {error}") from error
        if len(set(labels)) != len(labels):
            raise ValueError(f"Duplicate labels: {label}")
        yield Sample(row, path, image, labels)


def difference_hash(image: np.ndarray) -> int:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    reduced = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    bits = reduced[:, 1:] > reduced[:, :-1]
    return int.from_bytes(np.packbits(bits).tobytes(), "big")


def audit(root: Path, output: Path, previews: int, seed: int) -> dict:
    """Reject pixel duplicates and report cross-source dHash matches for human review."""
    if previews < 0:
        raise ValueError("Preview count cannot be negative.")
    rows = dataset_rows(root)
    output.mkdir(parents=True, exist_ok=False)
    report = {"manifest_sha256": file_digest(root / "manifest.json"), "splits": {}}
    exact = {}
    bands = defaultdict(list)
    rng = random.Random(seed)
    with (output / "near-duplicates.jsonl").open("x", encoding="utf-8") as pairs:
        cross_split = cross_group = 0
        for split in SPLITS:
            split_rows = [row for row in rows if row["split"] == split]
            preview_names = set(rng.sample([row["name"] for row in split_rows], min(previews, len(split_rows))))
            counts, sizes, positive_groups = Counter(), Counter(), defaultdict(set)
            negatives = 0
            for sample in samples(root, rows, split):
                row, img, labels = sample.row, sample.image, sample.labels
                digest = hashlib.sha256(str(img.shape).encode() + img.tobytes()).digest()
                key = f"{split}/{sample.path.name}"
                if digest in exact:
                    raise ValueError(f"Exact duplicate images: {exact[digest]}, {key}")
                exact[digest] = key
                value = difference_hash(img)
                # Five disjoint bands ensure every pair within four bit flips shares a band.
                keys = [(shift, (value >> shift) & 0x1FFF) for shift in range(0, 64, 13)]
                candidates = {entry for band in keys for entry in bands[band] if entry[2] != row["group"]}
                for prev_hash, prev_split, _, previous in sorted(candidates):
                    distance = (value ^ prev_hash).bit_count()
                    if distance <= 4:
                        cross_split += prev_split != split
                        cross_group += 1
                        pairs.write(json.dumps({"a": previous, "b": key, "distance": distance,
                                                "cross_split": prev_split != split}) + "\n")
                for band in keys:
                    bands[band].append((value, split, row["group"], key))
                negatives += not labels
                h, w = img.shape[:2]
                for cls, box in labels:
                    label = CLASSES[cls]
                    counts[label] += 1
                    positive_groups[label].add(row["group"])
                    fraction = box.xywh[2] * box.xywh[3] / (w * h)
                    bucket = "under_1pct" if fraction < .01 else "under_10pct" if fraction < .1 else "at_least_10pct"
                    sizes[f"{label}/{bucket}"] += 1
                if sample.path.name in preview_names:
                    for cls, box in labels:
                        draw_box(img, box, CLASSES[cls], (70, 225, 112))
                    if not cv2.imwrite(str(output / f"{split}-{sample.path.name}"), img):
                        raise OSError(f"Failed to write preview for {key}")
            report["splits"][split] = {
                "images": len(split_rows), "negatives": negatives,
                "sources": len({row["source_id"] for row in split_rows}),
                "groups": len({row["group"] for row in split_rows}),
                "boxes": {name: counts[name] for name in CLASSES},
                "positive_groups": {name: len(positive_groups[name]) for name in CLASSES},
                "relative_box_sizes": dict(sizes),
                "views": dict(Counter(row.get("view", "unspecified") for row in split_rows)),
                "venues": dict(Counter(row.get("venue", "unspecified") for row in split_rows)),
            }
    report["cross_group_near_pairs"] = cross_group
    report["cross_split_near_pairs"] = cross_split
    write_json(output / "stats.json", report)
    return report

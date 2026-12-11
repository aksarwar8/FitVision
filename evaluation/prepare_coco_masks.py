"""Build a small COCO person-mask evaluation cohort with image-level rights records."""

import argparse
import json
import re
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from pycocotools import mask as coco_mask

from fitvision.equipment.sources import file_digest, read_json, write_json

TERMS = re.compile(r"\b(tennis|baseball|soccer|skiing|skier|skateboard|snowboard|exercise|gym)\w*\b", re.I)
PHOTO_ID = re.compile(r"/(\d+)_")
REUSABLE = {"http://creativecommons.org/licenses/by/2.0/", "http://creativecommons.org/licenses/by-sa/2.0/"}
COCO_ROOT = "https://s3.us-east-1.amazonaws.com/images.cocodataset.org/val2017/"


def metadata(archive: Path):
    with zipfile.ZipFile(archive) as source:
        labels = json.loads(source.read("annotations/instances_val2017.json"))
        captions = json.loads(source.read("annotations/captions_val2017.json"))
    licenses = {row["id"]: row["url"] for row in labels["licenses"]}
    groups = defaultdict(list)
    for row in labels["annotations"]:
        if row["category_id"] == 1:
            groups[row["image_id"]].append(row)
    sports = {row["image_id"] for row in captions["annotations"] if TERMS.search(row["caption"])}
    return labels["images"], licenses, groups, sports


def candidates(archive: Path, output: Path) -> None:
    images, licenses, groups, sports = metadata(archive)
    selected = []
    for row in sorted(images, key=lambda item: item["id"]):
        license_url = licenses.get(row["license"])
        people = groups[row["id"]]
        match = PHOTO_ID.search(row.get("flickr_url", ""))
        if (license_url not in REUSABLE or not match or not people or any(p["iscrowd"] for p in people)):
            continue
        fraction = sum(p["area"] for p in people) / (row["width"] * row["height"])
        if .015 <= fraction <= .7:
            selected.append({"id": row["id"], "people": len(people), "sports": row["id"] in sports,
                             "flickr_id": match[1], "license_url": license_url})
    write_json(output, selected)


def prepare(archive: Path, review: Path, output: Path) -> None:
    images, licenses, groups, _ = metadata(archive)
    lookup = {row["id"]: row for row in images}
    choices = read_json(review)
    if len({row["id"] for row in choices}) != len(choices):
        raise ValueError("Selected COCO IDs must be unique.")
    output.mkdir(parents=True, exist_ok=False)
    manifest = []
    for row in choices:
        image = lookup[row["id"]]
        annotations = groups[row["id"]]
        license_url = licenses[image["license"]]
        flickr_id = PHOTO_ID.search(image["flickr_url"])[1]
        if (license_url not in REUSABLE or not annotations or any(p["iscrowd"] for p in annotations)
                or not row["creator"].strip() or flickr_id not in row["source_url"]
                or row["license_url"].rstrip("/").replace("https:", "http:") != license_url.rstrip("/")):
            raise ValueError(f"Rights or reference-mask checks failed for COCO {row['id']}.")
        name = image["file_name"]
        with urllib.request.urlopen(COCO_ROOT + name, timeout=25) as response:
            contents = response.read()
        path = output / name
        decoded = cv2.imdecode(np.frombuffer(contents, dtype=np.uint8), cv2.IMREAD_COLOR)
        if decoded is None or decoded.shape[:2] != (image["height"], image["width"]):
            raise ValueError(f"Unexpected source pixels for COCO {row['id']}.")
        path.write_bytes(contents)
        h, w = decoded.shape[:2]
        encoded = [rle for a in annotations for rle in coco_mask.frPyObjects(a["segmentation"], h, w)]
        mask = coco_mask.decode(coco_mask.merge(encoded)) * np.uint8(255)
        reference_name = f"{path.stem}-mask.png"
        if not cv2.imwrite(str(output / reference_name), mask):
            raise OSError(f"Could not write {reference_name}")
        manifest.append({"image": name, "mask": reference_name, "group": row["group"], "split": "test",
                         "license": row["license_url"], "creator": row["creator"],
                         "provenance": row["source_url"], "coco_id": image["id"], "people": len(annotations),
                         "image_sha256": file_digest(path), "mask_sha256": file_digest(output / reference_name)})
    write_json(output / "manifest.json", manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotations_zip", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--review", type=Path)
    args = parser.parse_args()
    if args.review:
        prepare(args.annotations_zip, args.review, args.output)
    else:
        candidates(args.annotations_zip, args.output)


if __name__ == "__main__":
    main()

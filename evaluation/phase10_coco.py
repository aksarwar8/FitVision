"""Acquire new COCO sports images after confirming individual Flickr rights."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from html import unescape
import json
from pathlib import Path
import re
import subprocess

from evaluation.prepare_coco_masks import PHOTO_ID, REUSABLE, metadata, prepare
from fitvision.equipment.sources import read_json, write_json

LD = re.compile(r'<script[^>]*type=["\']application/ld\+json["\'][^>]*>(.*?)</script>', re.I | re.S)
PHOTO = re.compile(r"^https://www\.flickr\.com/photos/([^/]+)/([0-9]+)/?$")


def verified_flickr(html, photo_id, license_url):
    """Confirm the photo-specific structured license agrees with COCO."""
    for match in LD.finditer(html):
        try:
            obj = json.loads(match.group(1))
        except ValueError:
            continue
        objects = obj.get("@graph", [obj]) if isinstance(obj, dict) else obj
        for item in objects:
            if not isinstance(item, dict) or item.get("@type") != "ImageObject":
                continue
            canonical = PHOTO.fullmatch(unescape(item.get("acquireLicensePage", "")))
            current = item.get("license", "").rstrip("/").replace("http:", "https:")
            if (canonical and canonical[2] == str(photo_id)
                    and current == license_url.rstrip("/").replace("http:", "https:")
                    and re.search(rf"/{re.escape(str(photo_id))}_", item.get("contentUrl", ""))):
                return {"creator": canonical[1], "group": f"flickr-{canonical[1]}",
                        "license_url": current + "/", "source_url": canonical[0].rstrip("/")}
    return None


def fetch_photo(task):
    image_id, photo_id, license_url, cache = task
    file = cache / f"{photo_id}.html"
    if not file.exists():
        response = subprocess.run(["curl.exe", "-fLsS", "--max-time", "12",
                                   f"https://www.flickr.com/photo.gne?id={photo_id}", "-o", str(file)],
                                  capture_output=True)
        if response.returncode:
            return None
    review = verified_flickr(file.read_text(encoding="utf-8", errors="replace"), photo_id, license_url)
    return {"id": image_id, **review} if review else None


def discover(archive, exclude, output, cache, target):
    images, licenses, people, sports = metadata(archive)
    past = read_json(exclude)
    prior_ids = {row["id"] for row in past}
    groups = {row["group"] for row in past}
    tasks = []
    for row in sorted(images, key=lambda row: row["id"]):
        identity = row["id"]
        instances = people[identity]
        rights = licenses[row["license"]]
        match = PHOTO_ID.search(row.get("flickr_url", ""))
        if (identity in prior_ids or identity not in sports or rights not in REUSABLE
                or not match or not instances or any(x["iscrowd"] for x in instances)):
            continue
        fraction = sum(x["area"] for x in instances) / (row["width"] * row["height"])
        if .018 <= fraction <= .70:
            tasks.append((identity, match[1], rights, cache))
    cache.mkdir(parents=True, exist_ok=True)
    approved = []
    with ThreadPoolExecutor(max_workers=10) as pool:
        for start in range(0, min(250, len(tasks)), 30):
            for result in pool.map(fetch_photo, tasks[start:start+30]):
                if result is not None and result["group"] not in groups:
                    approved.append(result)
                    groups.add(result["group"])
                    if len(approved) >= target:
                        break
            if len(approved) >= target:
                break
    if not approved:
        raise ValueError("No individually licensed sports images were confirmed.")
    write_json(output, approved)
    print(f"{len(approved)} new image rights records")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("review", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--discover", action="store_true")
    parser.add_argument("--target", type=int, default=18)
    parser.add_argument("--historic", type=Path, default=Path("evaluation/results/real_coco_mask_review.json"))
    args = parser.parse_args()
    if args.discover:
        discover(args.archive, args.historic, args.review, args.output.parent / "flickr-cache", args.target)
    prepare(args.archive, args.review, args.output)


if __name__ == "__main__":
    main()

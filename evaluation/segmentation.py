"""Score person masks only against explicit, rights-cleared reference annotations."""

import argparse
from pathlib import Path

import cv2

from fitvision.equipment.sources import file_digest, read_json, write_json
from fitvision.segmentation import PersonSegmenter, mask_overlap
from fitvision.video import VideoFrame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--threshold", type=float, default=.5)
    args = parser.parse_args()
    rows = read_json(args.manifest)
    if not rows:
        parser.error("A nonempty labeled mask manifest is required.")
    owners, reports = {}, []
    for i, row in enumerate(rows):
        split = row["split"]
        if (split not in ("val", "test") or any(not row[k].strip() for k in ("group", "license", "provenance"))
                or owners.setdefault(row["group"], split) != split):
            raise ValueError("References require group-disjoint validation/test, rights and provenance.")
        image = cv2.imread(str(args.manifest.parent / row["image"]), cv2.IMREAD_COLOR)
        mask = cv2.imread(str(args.manifest.parent / row["mask"]), cv2.IMREAD_GRAYSCALE)
        if image is None or mask is None or not ((mask == 0) | (mask == 255)).all():
            raise ValueError(f"Expected a readable image and a binary 0/255 mask for row {i}.")
        with PersonSegmenter(args.model, args.threshold) as segmenter:
            foreground = segmenter.segment(VideoFrame(0, 0, image))
        reports.append({"image": row["image"], "split": split, **mask_overlap(foreground.mask, mask)})
    summary = {}
    for split in ("val", "test"):
        data = [row for row in reports if row["split"] == split]
        if data:
            intersections = sum(row["intersection"] for row in data)
            union = sum(row["union"] for row in data)
            denominators = sum(row["pixel_count_sum"] for row in data)
            summary[split] = {"images": len(data), "micro_iou": intersections / union if union else None,
                              "micro_dice": 2 * intersections / denominators if denominators else None}
    write_json(args.output, {"summary": summary, "images": reports, "threshold": args.threshold,
                             "manifest_sha256": file_digest(args.manifest),
                             "model_sha256": file_digest(args.model)})


if __name__ == "__main__":
    main()

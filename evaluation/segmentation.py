"""Score person masks only against explicit, rights-cleared reference annotations."""

import argparse
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np

from fitvision.equipment.sources import file_digest, read_json, write_json
from fitvision.segmentation import PersonSegmenter, mask_overlap
from fitvision.video import VideoFrame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--threshold", type=float, default=.5)
    parser.add_argument("--failure-dir", type=Path)
    args = parser.parse_args()
    rows = read_json(args.manifest)
    if not rows:
        parser.error("A nonempty labeled mask manifest is required.")
    owners, reports = {}, []
    if args.failure_dir:
        args.failure_dir.mkdir(parents=True, exist_ok=False)
    for i, row in enumerate(rows):
        split = row["split"]
        if (split not in ("val", "test") or any(not row[k].strip() for k in ("group", "license", "provenance"))
                or owners.setdefault(row["group"], split) != split):
            raise ValueError("References require group-disjoint validation/test, rights and provenance.")
        paths = [args.manifest.parent / row[key] for key in ("image", "mask")]
        for key, path in zip(("image", "mask"), paths):
            expected = row.get(key + "_sha256")
            if expected and file_digest(path) != expected:
                raise ValueError(f"Reference {key} changed: {path}")
        image = cv2.imread(str(paths[0]), cv2.IMREAD_COLOR)
        mask = cv2.imread(str(paths[1]), cv2.IMREAD_GRAYSCALE)
        if image is None or mask is None or not ((mask == 0) | (mask == 255)).all():
            raise ValueError(f"Expected a readable image and a binary 0/255 mask for row {i}.")
        # Independent stills use fresh VIDEO state, then one warm pass on the same
        # pixels for a comparable inference timer. The first prediction is scored.
        with PersonSegmenter(args.model, args.threshold) as segmenter:
            foreground = segmenter.segment(VideoFrame(0, 0, image))
            start = perf_counter_ns()
            segmenter.segment(VideoFrame(1, 33, image))
            latency = (perf_counter_ns() - start) / 1e6
        overlap = mask_overlap(foreground.mask, mask)
        reports.append({"image": row["image"], "split": split, "people": row.get("people"),
                        "latency_ms": latency, **overlap})
        if args.failure_dir and overlap["iou"] is not None and overlap["iou"] < .75:
            truth = mask > 0
            preview = image.copy()
            preview[truth & ~foreground.mask] = (30, 30, 230)
            preview[foreground.mask & ~truth] = (230, 130, 30)
            if not cv2.imwrite(str(args.failure_dir / (paths[0].stem + "-errors.jpg")), preview):
                raise OSError("Could not save segmentation error preview.")
    summary = {}
    for split in ("val", "test"):
        data = [row for row in reports if row["split"] == split]
        if data:
            intersections = sum(row["intersection"] for row in data)
            union = sum(row["union"] for row in data)
            denominators = sum(row["pixel_count_sum"] for row in data)
            iou = [row["iou"] for row in data if row["iou"] is not None]
            dice = [row["dice"] for row in data if row["dice"] is not None]
            times = [row["latency_ms"] for row in data]
            summary[split] = {"images": len(data), "micro_iou": intersections / union if union else None,
                              "micro_dice": 2 * intersections / denominators if denominators else None,
                              "mean_image_iou": float(np.mean(iou)) if iou else None,
                              "mean_image_dice": float(np.mean(dice)) if dice else None,
                              "p50_ms": float(np.median(times)), "p95_ms": float(np.percentile(times, 95))}
    write_json(args.output, {"summary": summary, "images": reports, "threshold": args.threshold,
                             "manifest_sha256": file_digest(args.manifest),
                             "model_sha256": file_digest(args.model)})


if __name__ == "__main__":
    main()

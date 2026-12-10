"""Prepare fixed evaluation excerpts or score exported repetition events."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

CLIPS = {
    "curl": ("curl-cdc.webm", 34.5, 46.2),
    "press": ("press-cdc.webm", 20.8, 29.85),
    "squat": ("squat-cdc.webm", 17.4, 32.4),
}
ANNOTATIONS = Path(__file__).with_name("phase3_annotations.csv")


def prepare(directory: Path, clips=CLIPS) -> None:
    import cv2

    for name, (source, first_s, stop_s) in clips.items():
        output = directory / f"{name}-eval.avi"
        if output.exists():
            raise FileExistsError(output)
        capture = cv2.VideoCapture(str(directory / source))
        writer = None
        try:
            if not capture.isOpened():
                raise OSError(f"Could not open {source}")
            fps = capture.get(cv2.CAP_PROP_FPS)
            if fps <= 0:
                raise ValueError(f"Missing FPS for {source}")
            first, stop = round(first_s * fps), round(stop_s * fps)
            capture.set(cv2.CAP_PROP_POS_FRAMES, first)
            for index in range(first, stop):
                ok, image = capture.read()
                if not ok:
                    raise OSError(f"Cannot decode frame {index} of {source}")
                if writer is None:
                    height, width = image.shape[:2]
                    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"MJPG"),
                                             fps, (width, height))
                    if not writer.isOpened():
                        raise OSError(f"Could not open {output} for writing")
                writer.write(image)
        finally:
            capture.release()
            if writer is not None:
                writer.release()
        print(f"{output}: {stop - first} frames, source frames [{first}, {stop}), {fps:.5f} FPS")


def matched_events(reference: list[tuple[int, int]], predictions: list[tuple[int, int]],
                   tolerance_ms: int) -> int:
    """Maximize one-to-one matches in chronological order with both boundaries in tolerance."""
    ordered_predictions = sorted(predictions)
    previous = [0] * (len(predictions) + 1)
    for start, end in sorted(reference):
        current = [0]
        for index, (pred_start, pred_end) in enumerate(ordered_predictions, start=1):
            within = max(abs(start - pred_start), abs(end - pred_end)) <= tolerance_ms
            best = max(previous[index], current[-1])
            current.append(max(best, previous[index - 1] + 1) if within else best)
        previous = current
    return previous[-1]


def score(directory: Path, tolerance_ms: int) -> None:
    clips = {}
    with ANNOTATIONS.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            key = (row["split"], row["clip"])
            clips.setdefault(key, []).append((int(row["start_ms"]), int(row["end_ms"])))
    errors = []
    tp = predictions_total = labels_total = 0
    for (split, clip), reference in clips.items():
        events = json.loads((directory / f"{clip}-reps.json").read_text(encoding="utf-8"))
        predictions = [(event["start_ms"], event["end_ms"]) for event in events]
        matched = matched_events(reference, predictions, tolerance_ms)
        error = abs(len(predictions) - len(reference))
        precision = f"{matched / len(predictions):.3f}" if predictions else "undefined"
        recall = f"{matched / len(reference):.3f}" if reference else "undefined"
        print(f"{split}/{clip}: actual={len(reference)} predicted={len(predictions)} "
              f"absolute_error={error} matched={matched} precision={precision} recall={recall}")
        print(f"  reference {reference}\n  predicted {predictions}")
        if split == "evaluation":
            errors.append(error)
            tp += matched
            predictions_total += len(predictions)
            labels_total += len(reference)
    precision = f"{tp / predictions_total:.3f}" if predictions_total else "undefined"
    recall = f"{tp / labels_total:.3f}" if labels_total else "undefined"
    print(f"Held-out count MAE={mean(errors):.3f}; precision={precision}; recall={recall}; "
          f"matched={tp}; tolerance={tolerance_ms} ms at each boundary")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "score"))
    parser.add_argument("--directory", type=Path, default=Path("artifacts/phase3"))
    parser.add_argument("--tolerance-ms", type=int, default=700)
    args = parser.parse_args()
    if args.tolerance_ms < 0:
        parser.error("Tolerance must be nonnegative.")
    if args.action == "prepare":
        prepare(args.directory)
    else:
        score(args.directory, args.tolerance_ms)

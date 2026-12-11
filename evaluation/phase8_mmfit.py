"""Materialize the contiguous CC BY 4.0 MM-Fit evaluation excerpt."""

import argparse
from pathlib import Path

import cv2

from fitvision.equipment.sources import file_digest, read_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, default=Path("evaluation/results/phase8_reviewed_cohort.json"))
    parser.add_argument("--downloaded-video", type=Path)
    args = parser.parse_args()
    row = next(item for item in read_json(args.cohort)["clips"] if item["id"] == "natural-w13")
    output = Path(row["path"])
    if output.exists():
        if file_digest(output) != row["sha256"]:
            raise ValueError("Existing excerpt does not match the benchmark hash.")
        return
    url = "https://zenodo.org/records/7672767/files/w13_rgb.mp4?download=1"
    capture = cv2.VideoCapture(str(args.downloaded_video or url), cv2.CAP_FFMPEG,
                               [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 20000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 22000])
    first, source_fps, output_fps = (row[k] for k in ("source_first_frame", "source_fps", "output_fps"))
    writer = None
    temporary = output.with_suffix(".partial.avi")
    try:
        if not capture.isOpened() or not capture.set(cv2.CAP_PROP_POS_FRAMES, first):
            raise OSError("MM-Fit video seek failed. Try a local original.")
        if abs(capture.get(cv2.CAP_PROP_FPS) - source_fps) > .01:
            raise ValueError("Unexpected source frame rate.")
        output.parent.mkdir(parents=True, exist_ok=True)
        for index in range(row["source_frame_count"]):
            if not capture.grab():
                raise OSError(f"Missing source frame {first + index}.")
            if index % (source_fps // output_fps):
                continue
            ok, image = capture.retrieve()
            if not ok:
                raise OSError(f"Cannot retrieve source frame {first + index}.")
            if writer is None:
                if abs(capture.get(cv2.CAP_PROP_POS_FRAMES) - first - 1) > 1:
                    raise OSError("Video seek did not reach the annotated source frame.")
                size = 640, round(image.shape[0] * 640 / image.shape[1])
                writer = cv2.VideoWriter(str(temporary), cv2.VideoWriter_fourcc(*"MJPG"), float(output_fps), size)
                if not writer.isOpened():
                    raise OSError("Cannot open the MJPEG writer.")
            writer.write(cv2.resize(image, size))
    finally:
        capture.release()
        if writer is not None:
            writer.release()
    if file_digest(temporary) != row["sha256"]:
        raise ValueError("Generated excerpt differs from the release checksum.")
    temporary.replace(output)


if __name__ == "__main__":
    main()

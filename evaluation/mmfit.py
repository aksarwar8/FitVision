"""Acquire a deterministic subject-disjoint MM-Fit video pilot."""

import argparse
import csv
import io
import time
import urllib.request
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2

ANNOTATION_ARCHIVE = "https://s3.eu-west-2.amazonaws.com/vradu.uk/mm-fit.zip"
RGB_RECORD = "https://zenodo.org/records/7672767"
# Workout-to-participant IDs from the MM-Fit authors' EDA notebook. One workout per subject.
WORKOUTS = {
    "train": (("w01", 0), ("w02", 1), ("w16", 5), ("w17", 6), ("w18", 7)),
    "val": (("w12", 3), ("w19", 8)),
    "test": (("w00", 2), ("w13", 4), ("w20", 9)),
}
TARGETS = {"squats": "squat", "bicep_curls": "bicep-curl",
           "dumbbell_shoulder_press": "shoulder-press"}
FPS = 30
SAMPLE_EVERY = 3
CLIP_FRAMES = 7 * FPS


class RemoteZip(io.RawIOBase):
    """Read ZIP directory and label members via ordinary HTTP byte ranges."""

    def __init__(self, url: str) -> None:
        self.url = url
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=30) as response:
            self.length = int(response.headers["Content-Length"])
        self.position = 0

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = 0) -> int:
        origin = (0, self.position, self.length)[whence]
        self.position = origin + offset
        return self.position

    def read(self, size: int = -1) -> bytes:
        end = self.length if size < 0 else min(self.position + size, self.length)
        if end <= self.position:
            return b""
        request = urllib.request.Request(self.url, headers={"Range": f"bytes={self.position}-{end - 1}"})
        with urllib.request.urlopen(request, timeout=30) as response:
            if response.status != 206 or not response.headers["Content-Range"].startswith(
                f"bytes {self.position}-{end - 1}/"
            ):
                raise OSError("Unexpected byte range response for the MM-Fit annotation archive.")
            contents = response.read(end - self.position)
        self.position += len(contents)
        return contents


@dataclass(frozen=True, slots=True)
class Clip:
    video: str
    source_id: str
    subject_id: str
    split: str
    label: str
    view: str
    license: str
    source_start_frame: int
    source_stop_frame: int
    source_activity: str


def plan(sets_per_exercise: int = 1) -> list[Clip]:
    clips = []
    with zipfile.ZipFile(RemoteZip(ANNOTATION_ARCHIVE)) as archive:
        for split, participants in WORKOUTS.items():
            for workout, subject in participants:
                rows = archive.read(f"mm-fit/{workout}/{workout}_labels.csv").decode("utf-8").splitlines()
                ordered = sorted((int(start), int(end), name.strip())
                                 for start, end, _, name in csv.reader(rows))
                chosen = []
                for label, count in (*[(name, 2) for name in TARGETS], ("pushups", 1), ("lunges", 1)):
                    selected = [entry for entry in ordered
                                if entry[2] == label and entry[1] - entry[0] >= CLIP_FRAMES][:count]
                    chosen.extend(selected)
                for first, second in zip(ordered, ordered[1:]):
                    if second[0] - first[1] > CLIP_FRAMES + FPS:
                        chosen.append((first[1] + 1, second[0] - 1, "between-sets"))
                        break
                else:
                    raise ValueError(f"No sufficiently long between-set interval for {workout}.")
                selected = defaultdict(int)
                negative = "pushups" if subject % 2 == 0 else "lunges"
                for index, (begin, end, activity) in enumerate(sorted(chosen)):
                    if activity in TARGETS and selected[activity] >= sets_per_exercise:
                        continue
                    if activity in ("pushups", "lunges") and activity != negative:
                        continue
                    selected[activity] += 1
                    start = begin + (end - begin - CLIP_FRAMES) // 2
                    clips.append(Clip(f"clips/{workout}-{index:02d}.avi", f"mmfit/{workout}", f"mmfit-p{subject}",
                                      split, TARGETS.get(activity, "idle-other"), "left-rgb",
                                      "CC BY 4.0 (Zenodo 7672767)", start, start + CLIP_FRAMES, activity))
    for split in WORKOUTS:
        present = {clip.label for clip in clips if clip.split == split}
        if present != {*TARGETS.values(), "idle-other"}:
            raise ValueError(f"Selected workouts do not cover all classes in {split}.")
    return clips


def _write_clip(capture: cv2.VideoCapture, clip: Clip, path: Path) -> None:
    if not capture.set(cv2.CAP_PROP_POS_FRAMES, clip.source_start_frame):
        raise OSError(f"Could not seek to frame {clip.source_start_frame}.")
    partial = path.with_suffix(".partial.avi")
    writer = None
    try:
        for index in range(CLIP_FRAMES):
            if not capture.grab():
                raise OSError(f"Could not decode frame {clip.source_start_frame + index}.")
            if index % SAMPLE_EVERY:
                continue
            ok, frame = capture.retrieve()
            if not ok:
                raise OSError("Could not retrieve sampled RGB frame.")
            if index == 0 and abs(capture.get(cv2.CAP_PROP_POS_FRAMES) - (clip.source_start_frame + 1)) > 1:
                raise OSError("Video seek did not reach the annotated frame.")
            width = min(640, frame.shape[1])
            height = round(frame.shape[0] * width / frame.shape[1])
            if writer is None:
                writer = cv2.VideoWriter(str(partial), cv2.VideoWriter_fourcc(*"MJPG"),
                                         FPS / SAMPLE_EVERY, (width, height))
                if not writer.isOpened():
                    raise OSError(f"Could not write {partial}.")
            writer.write(cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA))
    finally:
        if writer is not None:
            writer.release()
    partial.replace(path)


def _acquire_workout(folder: Path, clips: list[Clip]) -> None:
    capture = None
    workout = clips[0].source_id.split("/")[-1]
    url = f"{RGB_RECORD}/files/{workout}_rgb.mp4?download=1"
    try:
        for clip in clips:
            output = folder / clip.video
            if output.exists():
                continue
            for attempt in range(3):
                try:
                    if capture is None:
                        capture = cv2.VideoCapture(
                            url, cv2.CAP_FFMPEG,
                            [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 15000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 25000],
                        )
                        if not capture.isOpened() or abs(capture.get(cv2.CAP_PROP_FPS) - FPS) > 0.1:
                            raise OSError(f"Could not open {url} as 30 FPS RGB footage.")
                    _write_clip(capture, clip, output)
                    print(f"{clip.split} {clip.video} {clip.label} ({clip.source_activity})", flush=True)
                    break
                except OSError:
                    if capture is not None:
                        capture.release()
                        capture = None
                    if attempt == 2:
                        raise
                    time.sleep(2)
    finally:
        if capture is not None:
            capture.release()


def acquire(folder: Path, sets_per_exercise: int, workers: int) -> None:
    if (folder / "manifest.csv").exists():
        raise FileExistsError(folder / "manifest.csv")
    (folder / "clips").mkdir(parents=True, exist_ok=True)
    clips = plan(sets_per_exercise)
    by_workout = defaultdict(list)
    for clip in clips:
        by_workout[clip.source_id].append(clip)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(_acquire_workout, folder, group) for group in by_workout.values()]
        for job in jobs:
            job.result()
    with (folder / "manifest.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(asdict(clips[0])))
        writer.writeheader()
        writer.writerows(asdict(clip) for clip in clips)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("artifacts/phase4/mmfit"))
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--sets-per-exercise", type=int, choices=(1, 2), default=1)
    parser.add_argument("--workers", type=int, choices=(1, 2, 3, 4), default=3)
    args = parser.parse_args()
    if args.plan_only:
        clips = plan(args.sets_per_exercise)
        print(f"Planned {len(clips)} excerpts for {len({clip.subject_id for clip in clips})} subjects.")
        for split in WORKOUTS:
            print(split, {label: sum(clip.split == split and clip.label == label for clip in clips)
                          for label in (*TARGETS.values(), "idle-other")})
    else:
        acquire(args.directory, args.sets_per_exercise, args.workers)

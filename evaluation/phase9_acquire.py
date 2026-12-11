"""Acquire fresh MM-Fit sessions for the same-participant diagnostic."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import asdict
from pathlib import Path
import zipfile

from evaluation.mmfit import ANNOTATION_ARCHIVE, CLIP_FRAMES, FPS, RGB_RECORD, TARGETS, Clip, RemoteZip, _acquire_workout
from fitvision.equipment.sources import file_digest, write_json

# All three recording sessions are new. The authors' EDA groups them with V1 train subjects.
SESSIONS = {"w03": 0, "w04": 1, "w06": 0}


def plan(workout, local_annotations=None):
    with zipfile.ZipFile(local_annotations or RemoteZip(ANNOTATION_ARCHIVE)) as archive:
        labels = archive.read(f"mm-fit/{workout}/{workout}_labels.csv").decode("utf-8")
    rows = sorted((int(a), int(b), label.strip()) for a, b, _, label in csv.reader(labels.splitlines()))
    clips = []
    for activity in (*TARGETS, "pushups", "between-sets"):
        if activity == "between-sets":
            pool = [(a[1] + FPS, b[0] - FPS) for a, b in zip(rows, rows[1:])
                    if b[0] - a[1] > CLIP_FRAMES + 2 * FPS]
        else:
            pool = [(a, b) for a, b, label in rows if label == activity and b - a >= CLIP_FRAMES]
        if not pool:
            raise ValueError(f"Missing sufficiently long {activity} in {workout}.")
        left, right = pool[0]
        start = (left + right - CLIP_FRAMES) // 2
        clips.append(Clip(f"clips/{workout}-{activity}.avi", f"mmfit/{workout}", f"mmfit-p{SESSIONS[workout]}",
                          "test", TARGETS.get(activity, "idle-other"), "rgb", "CC BY 4.0",
                          start, start + CLIP_FRAMES, activity))
    return sorted(clips, key=lambda row: row.source_start_frame)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--sessions", nargs="+", choices=SESSIONS, default=SESSIONS)
    parser.add_argument("--annotations", type=Path, help="Local copy of the original MM-Fit annotation ZIP.")
    args = parser.parse_args()
    (args.output / "clips").mkdir(parents=True, exist_ok=True)
    def acquire(workout):
        rows = plan(workout, args.annotations)
        _acquire_workout(args.output, rows)
        destination = args.output / f"{workout}-diagnostic.json"
        if destination.is_file():
            return
        write_json(destination, [
            {**asdict(row), "sha256": file_digest(args.output / row.video), "provenance": RGB_RECORD} for row in rows])
    with ThreadPoolExecutor(max_workers=len(args.sessions)) as pool:
        list(pool.map(acquire, args.sessions))


if __name__ == "__main__":
    main()

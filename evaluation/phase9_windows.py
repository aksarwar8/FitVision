"""Prepare frozen same-participant diagnostic and independent recognition windows."""

import argparse
from pathlib import Path

from evaluation.phase9_recognition import make_windows
from fitvision.equipment.sources import read_json, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifacts", type=Path)
    parser.add_argument("--pose", type=Path, default=Path("models/pose_landmarker_lite.task"))
    args = parser.parse_args()
    same = args.artifacts / "fresh"
    external = args.artifacts / "external"
    inventory = same / "merged-diagnostic.json"
    rows = [row for path in sorted(same.glob("w*-diagnostic.json")) for row in read_json(path)]
    if not rows:
        raise ValueError("Acquire the new MM-Fit sessions first.")
    if not inventory.exists():
        write_json(inventory, rows)
    elif read_json(inventory) != rows:
        raise ValueError("The recorded same-participant diagnostic inventory differs.")
    make_windows(inventory, same / "same-subject-windows.npz", args.pose, same)
    make_windows(external / "verified-clips.json", external / "windows.npz", args.pose)


if __name__ == "__main__":
    main()

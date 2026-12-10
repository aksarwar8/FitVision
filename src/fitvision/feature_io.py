"""Streaming feature exports for the CLI and readers for offline analysis."""

import csv
import json
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, fields
from pathlib import Path
from typing import Callable

from .features import JOINT_TRIPLETS, JOINT_TYPES, LANDMARK_COUNT, FrameFeatures, JointMeasurement

MEASUREMENT_KEYS = tuple(field.name for field in fields(JointMeasurement))
ANGLE_COLUMNS = tuple(f"{name}_{key}" for name in JOINT_TRIPLETS for key in MEASUREMENT_KEYS)
VALIDITY_COLUMNS = tuple(f"landmark_{index}_valid" for index in range(LANDMARK_COUNT))
ASYMMETRY_COLUMNS = tuple(f"{name}_asymmetry_deg" for name in JOINT_TYPES)
CSV_COLUMNS = ("frame_index", "timestamp_ms", *ANGLE_COLUMNS, *VALIDITY_COLUMNS, *ASYMMETRY_COLUMNS)


def _flat_record(row: dict) -> dict:
    record = {"frame_index": row["frame_index"], "timestamp_ms": row["timestamp_ms"]}
    for name, joint in row["joints"].items():
        record.update({f"{name}_{key}": joint[key] for key in MEASUREMENT_KEYS})
    record.update(zip(VALIDITY_COLUMNS, row["landmark_valid"], strict=True))
    record.update({f"{name}_asymmetry_deg": value for name, value in row["asymmetry_deg"].items()})
    return record


@contextmanager
def feature_writer(path: Path) -> Iterator[Callable[[FrameFeatures], None]]:
    """Write one frame at a time, creating a new CSV or JSON file."""
    suffix = path.suffix.lower()
    if suffix not in (".csv", ".json"):
        raise ValueError("Feature exports require a .csv or .json filename.")
    with path.open("x", encoding="utf-8", newline="") as stream:
        if suffix == ".csv":
            writer = csv.DictWriter(stream, fieldnames=CSV_COLUMNS)
            writer.writeheader()

            def write_csv(frame: FrameFeatures) -> None:
                writer.writerow(_flat_record(asdict(frame)))

            yield write_csv
        else:
            stream.write("[")
            first = True

            def write_json(frame: FrameFeatures) -> None:
                nonlocal first
                record = json.dumps(asdict(frame), allow_nan=False, separators=(",", ":"))
                stream.write(("\n" if first else ",\n") + record)
                first = False

            try:
                yield write_json
            finally:
                stream.write("\n]\n")


def read_angle_rows(path: Path) -> Iterator[dict]:
    """Read the common flat schema from either supported export."""
    with path.open(encoding="utf-8", newline="") as stream:
        if path.suffix.lower() == ".csv":
            yield from csv.DictReader(stream)
        elif path.suffix.lower() == ".json":
            rows = json.load(stream)
            if not isinstance(rows, list):
                raise ValueError("Expected a JSON array of FitVision feature records.")
            for row in rows:
                yield _flat_record(row)
        else:
            raise ValueError("Expected a FitVision .csv or .json export.")

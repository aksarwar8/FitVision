"""Serialize completed repetitions and an end-of-stream summary."""

import csv
import json
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, fields
from pathlib import Path
from typing import Protocol

from .repetitions import RepEvent, SessionSummary


class SummarySource(Protocol):
    def summary(self) -> SessionSummary: ...


def _format(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix not in (".csv", ".json"):
        raise ValueError("Repetition and summary exports require a .csv or .json filename.")
    return suffix


@contextmanager
def repetition_writer(path: Path, event_type: type[RepEvent] = RepEvent) -> Iterator[Callable[[RepEvent], None]]:
    suffix = _format(path)
    with path.open("x", encoding="utf-8", newline="") as stream:
        if suffix == ".csv":
            writer = csv.DictWriter(stream, fieldnames=[item.name for item in fields(event_type)])
            writer.writeheader()

            def write_csv(event: RepEvent) -> None:
                writer.writerow(asdict(event))

            yield write_csv
        else:
            stream.write("[")
            first = True

            def write_json(event: RepEvent) -> None:
                nonlocal first
                row = json.dumps(asdict(event), allow_nan=False)
                stream.write(("\n" if first else ",\n") + row)
                first = False

            try:
                yield write_json
            finally:
                stream.write("\n]\n")


@contextmanager
def summary_writer(path: Path, counter: SummarySource) -> Iterator[None]:
    suffix = _format(path)
    with path.open("x", encoding="utf-8", newline="") as stream:
        try:
            yield
        finally:
            summary = asdict(counter.summary())
            if suffix == ".csv":
                writer = csv.DictWriter(stream, fieldnames=list(summary))
                writer.writeheader()
                writer.writerow(summary)
            else:
                json.dump(summary, stream, indent=2, allow_nan=False)
                stream.write("\n")

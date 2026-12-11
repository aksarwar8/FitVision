"""Collect release-candidate metrics while preserving the historical result files."""

import argparse
from pathlib import Path

from fitvision.equipment.sources import file_digest, read_json, write_json

REPORTS = (
    "equipment-pilot-reviewed/audit/stats.json",
    "real-yolox-nano/run.json",
    "real-yolox-nano/metrics.json",
    "real-yolox-nano/export.json",
    "trained-runtime.json",
    "validation-selection.json",
    "detector-test/metrics.json",
    "tracking-validation.json",
    "tracking-test.json",
    "association-crop-baseline.json",
    "association-crop-fallback.json",
    "association-bench-baseline.json",
    "association-bench-fallback.json",
    "recognition-external/metrics.json",
    "coco-person-metrics.json",
    "integrated-real.json",
    "v1-regression/digests.json",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence_root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    reports, unavailable = {}, []
    for label in REPORTS:
        path = args.evidence_root / label
        if path.is_file():
            reports[label] = {"sha256": file_digest(path), "report": read_json(path)}
        else:
            unavailable.append(label)
    write_json(args.output, {"reports": reports, "unavailable": unavailable,
                             "dataset_scope": "manually reviewed small research pilot",
                             "release_status": "research candidate; maintain production defaults"})


if __name__ == "__main__":
    main()

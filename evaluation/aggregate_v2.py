"""Collect evidence without mixing fixture, diagnostic and held-out scores."""

import argparse
from pathlib import Path

from fitvision.equipment.sources import file_digest, read_json, write_json

EVIDENCE = (
    ("tracking-synthetic.json", "controlled_synthetic"),
    ("tracking-synthetic-interval3.json", "controlled_synthetic"),
    ("association-mmfit.json", "real_sparse_oracle_boxes"),
    ("association-barbell.json", "real_sparse_oracle_boxes"),
    ("profile-v2.json", "real_video_runtime"),
    ("detection-test/metrics.json", "candidate_held_out"),
    ("tracking-test.json", "candidate_held_out"),
    ("fusion-experiment/metrics.json", "candidate_held_out"),
    ("segmentation-test.json", "candidate_held_out"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifacts", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--baseline", type=Path, default=Path("evaluation/results"))
    args = parser.parse_args()
    report = {"v1_historical_reports": {}, "v2": {}, "missing_reports": []}

    def entry(path):
        return {"sha256": file_digest(path), "report": read_json(path)}

    for name in ("phase31_comparison.json", "phase4_pilot.json", "phase6_application.json"):
        report["v1_historical_reports"][name] = entry(args.baseline / name)
    for name, category in EVIDENCE:
        path = args.artifacts / name
        if path.is_file():
            report["v2"][name] = {"evidence": category, **entry(path)}
        else:
            report["missing_reports"].append(name)
    write_json(args.output, report)


if __name__ == "__main__":
    main()

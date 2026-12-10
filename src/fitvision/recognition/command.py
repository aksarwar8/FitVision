"""Offline FitVision recognition commands."""

import argparse
import json
from pathlib import Path
from typing import Sequence


def run(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(prog="fitvision recognition")
    actions = parser.add_subparsers(dest="action", required=True)
    inspect = actions.add_parser("inspect", help="audit grouping, classes, viewpoints and licenses")
    inspect.add_argument("manifest", type=Path)
    prepare = actions.add_parser("prepare", help="extract real video features and causal windows")
    prepare.add_argument("manifest", type=Path)
    prepare.add_argument("output", type=Path)
    prepare.add_argument("--model", type=Path, default=Path("models/pose_landmarker_lite.task"))
    prepare.add_argument("--frames", type=int, default=20)
    prepare.add_argument("--step-ms", type=int, default=100)
    prepare.add_argument("--hop", type=int, default=5)
    prepare.add_argument("--max-age-ms", type=int, default=150)
    prepare.add_argument("--pose-step-ms", type=int, default=0)
    prepare.add_argument("--max-width", type=int, default=640)
    train = actions.add_parser("train", help="train and independently evaluate the three models")
    train.add_argument("archive", type=Path)
    train.add_argument("output", type=Path)
    train.add_argument("--models", choices=("logistic", "gru", "cnn"), nargs="+",
                       default=["logistic", "gru", "cnn"])
    for name, cast, default in (
        ("seed", int, 1701), ("epochs", int, 30), ("patience", int, 7), ("batch", int, 64),
        ("hidden", int, 32), ("dropout", float, 0.2), ("learning-rate", float, 0.001),
        ("threads", int, 1), ("min-coverage", float, 0.25), ("confidence", float, 0.6),
    ):
        train.add_argument(f"--{name}", type=cast, default=default)
    args = parser.parse_args(argv)
    try:
        if args.action == "train":
            from .training import TrainConfig, train as train_models

            config = TrainConfig(**{k: v for k, v in vars(args).items()
                                    if k not in ("action", "archive", "output", "models")})
            train_models(args.archive, args.output, config, tuple(dict.fromkeys(args.models)))
            print(f"Model checkpoints and evaluation: {args.output}")
        else:
            from .dataset import describe_manifest, prepare as prepare_windows, read_manifest
            from .sequence import WindowSpec

            segments = read_manifest(args.manifest, check_content=args.action == "inspect")
            if args.action == "inspect":
                result = describe_manifest(segments)
            else:
                spec = WindowSpec(args.frames, args.step_ms, args.hop, args.max_age_ms)
                result = prepare_windows(segments, args.model, args.output, spec,
                                         pose_step_ms=args.pose_step_ms, max_width=args.max_width)
            print(json.dumps(result, indent=2, allow_nan=False))
    except ImportError as exc:
        parser.exit(1, f"{exc}. See the optional recognition setup in README.md.\n")
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        parser.exit(1, f"{exc}\n")
    return 0

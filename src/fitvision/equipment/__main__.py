"""Prepare, train, evaluate or run the optional equipment detector."""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

import cv2

from fitvision.video import OpenCVSource, VideoInputError

from .dataset import audit, convert
from .detector import DetectionConfig, YoloXDetector, draw_detections
from .evaluation import evaluate
from .sources import download_mmfit, extract_frames, plan_sources
from .training import stage_training, train


def run_stream(args) -> dict:
    if args.max_frames is not None and args.max_frames < 1:
        raise ValueError("--max-frames must be positive.")
    detector = YoloXDetector(args.model, args.size, DetectionConfig(args.confidence, args.nms))
    with ExitStack() as stack:
        source = stack.enter_context(OpenCVSource(args.video if args.video is not None else args.camera))
        records = stack.enter_context(args.jsonl.open("x", encoding="utf-8")) if args.jsonl else None
        window = "FitVision Equipment"
        if not args.no_display:
            cv2.namedWindow(window, cv2.WINDOW_NORMAL)
            stack.callback(cv2.destroyAllWindows)
        count = 0
        start = perf_counter()
        for frame in source.frames():
            detections = detector.detect(frame.bgr)
            if records is not None:
                payload = {
                    "frame": frame.index, "timestamp_ms": frame.timestamp_ms,
                    "detections": [{"class_id": item.class_id, "label": item.label,
                                    "confidence": item.confidence, "xyxy": item.box.xyxy}
                                   for item in detections],
                }
                records.write(json.dumps(payload) + "\n")
            count += 1
            if not args.no_display:
                cv2.imshow(window, draw_detections(frame.bgr, detections))
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27) or cv2.getWindowProperty(
                    window, cv2.WND_PROP_VISIBLE
                ) < 1:
                    break
            if count == args.max_frames:
                break
        return {"frames": count, "stream_fps": count / (perf_counter() - start)}


def add_inference_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--size", type=int, default=416)
    parser.add_argument("--confidence", type=float, default=.25)
    parser.add_argument("--nms", type=float, default=.45)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    get = sub.add_parser("download-mmfit", help="Download RGB footage with the Zenodo MD5")
    get.add_argument("recording")
    get.add_argument("md5")
    get.add_argument("output", type=Path)

    plan = sub.add_parser("plan", help="Freeze source groups before extracting frames")
    plan.add_argument("inventory", type=Path)
    plan.add_argument("output", type=Path)
    plan.add_argument("--seed", type=int, default=7)

    extract = sub.add_parser("extract", help="Extract annotation PNGs from the frozen plan")
    extract.add_argument("plan", type=Path)
    extract.add_argument("output", type=Path)
    extract.add_argument("--interval-ms", type=int, default=750)

    conversion = sub.add_parser("convert", help="Convert split-specific CVAT COCO annotations to YOLO")
    conversion.add_argument("frames", type=Path)
    conversion.add_argument("annotations", type=Path)
    conversion.add_argument("output", type=Path)
    conversion.add_argument("--mapping", type=Path)
    conversion.add_argument("--exclude", type=Path)

    inspect = sub.add_parser("audit", help="Validate, count and visualize YOLO data")
    inspect.add_argument("data", type=Path)
    inspect.add_argument("output", type=Path)
    inspect.add_argument("--previews", type=int, default=20)
    inspect.add_argument("--seed", type=int, default=7)

    stage = sub.add_parser("stage-training", help="Package train and validation data for Kaggle")
    stage.add_argument("data", type=Path)
    stage.add_argument("stats", type=Path)
    stage.add_argument("review", type=Path)
    stage.add_argument("output", type=Path)

    training = sub.add_parser("train", help="Fine-tune and export the two-class detector")
    training.add_argument("data", type=Path)
    training.add_argument("output", type=Path)
    training.add_argument("--pretrained", type=Path)
    training.add_argument("--device", choices=("0", "cpu"), default="0")
    training.add_argument("--size", type=int, default=416)
    training.add_argument("--epochs", type=int, default=80)
    training.add_argument("--batch", type=int, default=16)
    training.add_argument("--workers", type=int, default=2)
    training.add_argument("--lr", type=float, default=.0025)
    training.add_argument("--seed", type=int, default=7)
    training.add_argument("--mosaic", type=float, default=.5)
    training.add_argument("--mixup", type=float, default=0.0)
    training.add_argument("--patience", type=int, default=15)
    training.add_argument("--save-period", type=int, default=10)

    scoring = sub.add_parser("evaluate", help="Evaluate a frozen model on the independent test split")
    scoring.add_argument("data", type=Path)
    scoring.add_argument("model", type=Path)
    scoring.add_argument("output", type=Path)
    scoring.add_argument("--score-floor", type=float, default=.001)
    scoring.add_argument("--warmup", type=int, default=5)
    scoring.add_argument("--previews", type=int, default=50)
    scoring.add_argument("--split", choices=("val", "test"), default="test")
    add_inference_options(scoring)

    stream = sub.add_parser("detect", help="Detect equipment in a recording or live camera")
    stream.add_argument("model", type=Path)
    source = stream.add_mutually_exclusive_group(required=True)
    source.add_argument("--video", type=Path)
    source.add_argument("--camera", type=int)
    stream.add_argument("--jsonl", type=Path)
    stream.add_argument("--max-frames", type=int)
    stream.add_argument("--no-display", action="store_true")
    add_inference_options(stream)

    args = parser.parse_args(argv)
    try:
        match args.command:
            case "download-mmfit":
                download_mmfit(args.recording, args.md5, args.output)
            case "plan":
                plan_sources(args.inventory, args.output, args.seed)
            case "extract":
                extract_frames(args.plan, args.output, args.interval_ms)
            case "convert":
                convert(args.frames, args.annotations, args.output, args.mapping, args.exclude)
            case "audit":
                print(json.dumps(audit(args.data, args.output, args.previews, args.seed), indent=2))
            case "stage-training":
                stage_training(args.data, args.stats, args.review, args.output)
            case "train":
                train(args)
            case "evaluate":
                report = evaluate(args.data, args.model, args.output, size=args.size,
                                  confidence=args.confidence, nms=args.nms, score_floor=args.score_floor,
                                  warmup=args.warmup, previews=args.previews, split=args.split)
                print(json.dumps(report, indent=2))
            case "detect":
                print(json.dumps(run_stream(args), indent=2))
    except (ValueError, OSError, KeyError, TypeError, ImportError, RuntimeError, cv2.error) as error:
        parser.exit(1, f"Equipment {args.command}: {error}\n")
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

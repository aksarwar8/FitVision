"""Command line entry point for video and webcam sessions."""

import argparse
import json
import logging
import sys
from contextlib import ExitStack
from dataclasses import asdict
from math import isfinite
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
from numpy.typing import NDArray

from .adaptive import AdaptiveRepCounter, AdaptiveRepEvent, load_adaptive_config
from .exercises import PROFILES, STRATEGIES, load_profile
from .feature_io import feature_writer
from .features import JOINT_TYPES, FeatureConfig, FeatureExtractor, FrameFeatures
from .pipeline import RunMetrics, process_stream
from .plot import plot_angles
from .pose import MediaPipePoseEstimator, PoseConfig, PoseResult
from .render import draw_joint_angles, draw_repetitions
from .rep_io import repetition_writer, summary_writer
from .repetitions import Counter, RepCounter, RepEvent
from .video import OpenCVSource, VideoFrame

LOGGER = logging.getLogger(__name__)
WINDOW_TITLE = "FitVision"


def _probability(value: str) -> float:
    number = float(value)
    if not 0 <= number <= 1:
        raise argparse.ArgumentTypeError("must be between 0 and 1")
    return number


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def _nonnegative_ms(value: str) -> float:
    number = float(value)
    if not isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError("must be finite and nonnegative")
    return number


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Estimate and draw one human pose on the CPU.",
        epilog="See 'fitvision plot --help' or 'fitvision recognition --help'.",
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--video", type=Path, help="path to a recorded video")
    source.add_argument("--camera", type=int, metavar="INDEX", help="webcam index (usually 0)")
    parser.add_argument("--model", type=Path, default=Path("models/pose_landmarker_lite.task"),
                        help="path to a MediaPipe .task model bundle")
    parser.add_argument("--no-display", action="store_true", help="skip opening a preview window")
    parser.add_argument("--max-frames", type=_positive_int, help="stop after this many frames")
    parser.add_argument("--landmarks-out", type=Path, metavar="JSONL",
                        help="export frame timestamps and landmarks to a new file")
    parser.add_argument("--min-detection", type=_probability, default=0.5)
    parser.add_argument("--min-presence", type=_probability, default=0.5)
    parser.add_argument("--min-tracking", type=_probability, default=0.5)
    parser.add_argument("--min-visibility", type=_probability, default=0.5,
                        help="minimum visibility for drawing, from 0 to 1 (default 0.5)")
    parser.add_argument("--features-out", type=Path, action="append", metavar="CSV_OR_JSON",
                        help="export frame features to a new .csv or .json file (repeatable)")
    parser.add_argument("--overlay-angles", action="store_true",
                        help="show smoothed joint angles in the preview")
    parser.add_argument("--feature-min-visibility", type=_probability, default=0.5)
    parser.add_argument("--feature-min-presence", type=_probability, default=0.5)
    parser.add_argument("--smoothing-ms", type=_nonnegative_ms, default=150.0,
                        help="EMA time constant in ms, 0 disables smoothing (default 150)")
    parser.add_argument("--max-gap-ms", type=_nonnegative_ms, default=250.0,
                        help="maximum interval between usable observations in ms (default 250)")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--exercise", choices=PROFILES, help="count repetitions of this exercise")
    selection.add_argument("--auto-model", type=Path, metavar="CHECKPOINT",
                           help="opt in to automatic exercise recognition and counting")
    parser.add_argument("--recognition-out", type=Path, metavar="JSONL",
                        help="export timestamped automatic predictions and routed exercises")
    parser.add_argument("--recognition-confidence", type=_probability,
                        help="override the checkpoint's recognition confidence threshold")
    parser.add_argument("--recognition-hold-ms", type=_nonnegative_ms, default=600.0)
    parser.add_argument("--recognition-smoothing-ms", type=_nonnegative_ms, default=350.0)
    parser.add_argument("--counter", choices=("fixed", "adaptive"), default="fixed",
                        help="repetition algorithm (default: fixed)")
    parser.add_argument("--adaptive-config", type=Path, metavar="JSON",
                        help="override movement detection and calibration parameters")
    parser.add_argument("--side", choices=STRATEGIES, help="override the exercise measurement strategy")
    parser.add_argument("--exercise-profile", type=Path, metavar="JSON",
                        help="override exercise thresholds and joint definitions")
    parser.add_argument("--reps-out", type=Path, action="append", metavar="CSV_OR_JSON",
                        help="export completed repetition events (repeatable)")
    parser.add_argument("--summary-out", type=Path, action="append", metavar="CSV_OR_JSON",
                        help="export the session summary (repeatable)")
    parser.add_argument("--verbose", action="store_true", help="include debug logs and tracebacks")
    return parser


def _plot(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(prog="fitvision plot", description="Plot exported joint angles.")
    parser.add_argument("input", type=Path, help="FitVision feature CSV or JSON")
    parser.add_argument("--output", type=Path, required=True, help="new PNG file")
    parser.add_argument("--joints", choices=JOINT_TYPES, nargs="+", default=list(JOINT_TYPES))
    args = parser.parse_args(argv)
    try:
        plot_angles(args.input, args.output, args.joints)
    except (OSError, ValueError, ImportError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "recognition":
        from .recognition.command import run

        return run(argv[1:])
    if argv and argv[0] == "plot":
        return _plot(argv[1:])
    parser = _parser()
    args = parser.parse_args(argv)
    if args.overlay_angles and args.no_display:
        parser.error("--overlay-angles requires the preview window.")
    counting = args.exercise or args.auto_model
    if not counting and (args.side or args.reps_out or args.summary_out or args.counter == "adaptive"):
        parser.error("Counter options and rep exports require --exercise or --auto-model.")
    if (args.exercise_profile or args.adaptive_config) and not args.exercise:
        parser.error("Per-exercise profile overrides require manual --exercise selection.")
    if args.recognition_out and not args.auto_model:
        parser.error("--recognition-out requires --auto-model.")
    if args.adaptive_config and args.counter != "adaptive":
        parser.error("--adaptive-config requires --counter adaptive.")
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(levelname)s %(name)s: %(message)s")
    config = PoseConfig(args.model, args.min_detection, args.min_presence, args.min_tracking)
    source = args.video if args.video is not None else args.camera
    metrics = RunMetrics()
    extractor = None
    if args.features_out or args.overlay_angles or counting:
        extractor = FeatureExtractor(FeatureConfig(
            min_visibility=args.feature_min_visibility,
            min_presence=args.feature_min_presence,
            smoothing_ms=args.smoothing_ms,
            max_gap_ms=args.max_gap_ms,
        ))
    if args.auto_model and extractor.config != FeatureConfig():
        parser.error("Automatic checkpoints use the default Phase 2 feature settings.")

    counter: Counter | None = None
    automatic = None
    event_type: type[RepEvent] = RepEvent
    try:
        if args.exercise:
            profile = load_profile(args.exercise, args.exercise_profile, args.side)
            if args.counter == "adaptive":
                counter = AdaptiveRepCounter(profile, load_adaptive_config(args.exercise, args.adaptive_config))
                event_type = AdaptiveRepEvent
            else:
                counter = RepCounter(profile)
        if args.auto_model:
            from .recognition.live import AutomaticCounter, CausalRecognizer
            from .recognition.models import load_predictor

            predictor = load_predictor(args.auto_model)
            confidence = predictor.confidence if args.recognition_confidence is None else args.recognition_confidence
            recognizer = CausalRecognizer(predictor, confidence, args.recognition_smoothing_ms)

            def build_counter(exercise: str) -> Counter:
                profile = load_profile(exercise, strategy=args.side)
                return AdaptiveRepCounter(profile) if args.counter == "adaptive" else RepCounter(profile)

            automatic = AutomaticCounter(recognizer, build_counter, args.recognition_hold_ms)
            if args.counter == "adaptive":
                event_type = AdaptiveRepEvent
        with ExitStack() as stack:
            capture = stack.enter_context(OpenCVSource(source))
            estimator = stack.enter_context(MediaPipePoseEstimator(config))
            if not args.no_display:
                cv2.namedWindow(WINDOW_TITLE, cv2.WINDOW_NORMAL)
                stack.callback(cv2.destroyAllWindows)
            output = None
            if args.landmarks_out is not None:
                output = stack.enter_context(args.landmarks_out.open("x", encoding="utf-8"))
            feature_outputs = [
                stack.enter_context(feature_writer(path)) for path in args.features_out or ()
            ]
            rep_outputs = [
                stack.enter_context(repetition_writer(path, event_type)) for path in args.reps_out or ()
            ]
            summary_source = automatic or counter
            if summary_source is not None:
                for path in args.summary_out or ():
                    stack.enter_context(summary_writer(path, summary_source))
            if automatic is not None and args.recognition_out:
                prediction_stream = stack.enter_context(args.recognition_out.open("x", encoding="utf-8"))

                def write_prediction(prediction, route: str) -> None:
                    record = {**asdict(prediction), "routed_label": route}
                    prediction_stream.write(json.dumps(record, allow_nan=False) + "\n")

                automatic.on_prediction = write_prediction

            def consume_rep(event: RepEvent) -> None:
                for write_rep in rep_outputs:
                    write_rep(event)

            def consume_features(features: FrameFeatures, annotated: NDArray[np.uint8]) -> None:
                for write_features in feature_outputs:
                    write_features(features)
                if args.overlay_angles:
                    draw_joint_angles(annotated, features)

            def consume(
                frame: VideoFrame, pose: PoseResult, annotated: NDArray[np.uint8]
            ) -> bool:
                if output is not None:
                    record = {
                        "frame_index": frame.index,
                        "timestamp_ms": frame.timestamp_ms,
                        "landmarks": [
                            {
                                "index": point.index, "x": point.x, "y": point.y, "z": point.z,
                                "visibility": point.visibility,
                            }
                            for point in pose.landmarks
                        ],
                    }
                    output.write(json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n")
                if args.no_display:
                    return True
                if counter is not None:
                    draw_repetitions(annotated, counter)
                elif automatic is not None:
                    if automatic.active is not None:
                        draw_repetitions(annotated, automatic.active)
                    cv2.putText(annotated, f"Auto: {automatic.switch.label} | Total: {automatic.repetitions}",
                                (8, max(20, annotated.shape[0] - 65)), cv2.FONT_HERSHEY_SIMPLEX,
                                0.55, (255, 255, 255), 1, cv2.LINE_AA)
                cv2.imshow(WINDOW_TITLE, annotated)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    return False
                try:
                    return cv2.getWindowProperty(WINDOW_TITLE, cv2.WND_PROP_VISIBLE) >= 1
                except cv2.error:
                    # Some HighGUI backends remove the window before this query.
                    return False

            process_stream(
                capture.frames(),
                estimator,
                consume,
                metrics,
                min_visibility=args.min_visibility,
                max_frames=args.max_frames,
                feature_extractor=extractor,
                consume_features=consume_features,
                rep_counter=counter,
                recognition=automatic,
                consume_rep=consume_rep,
            )
    except KeyboardInterrupt:
        LOGGER.info("Interrupted by user.")
        return 130
    except (OSError, ValueError, RuntimeError, ImportError, cv2.error) as exc:
        LOGGER.error("%s", exc, exc_info=args.verbose)
        return 1
    finally:
        if metrics.frames:
            print(
                f"Processed {metrics.frames} frames ({metrics.frames_with_pose} with pose) "
                f"in {metrics.elapsed_ns / 1_000_000_000:.3f} s\n"
                f"Pose inference latency (ms) mean {metrics.mean_inference_ms:.2f}, "
                f"max {metrics.inference_max_ns / 1_000_000:.2f}\n"
                f"Processing FPS {metrics.processing_fps:.2f}",
                flush=True,
            )
            if metrics.feature_frames:
                print(
                    f"Feature extraction latency (ms) mean {metrics.mean_feature_ms:.3f}, "
                    f"max {metrics.feature_max_ns / 1_000_000:.3f}",
                    flush=True,
                )
            if counter is not None and metrics.counter_frames:
                print(
                    f"{counter.profile.name}: {counter.repetitions} completed repetitions\n"
                    f"Counter processing latency (ms) mean {metrics.mean_counter_ms:.3f}, "
                    f"max {metrics.counter_max_ns / 1_000_000:.3f}",
                    flush=True,
                )
            if automatic is not None and metrics.counter_frames:
                summary = automatic.summary()
                print(
                    f"Automatic: {summary.repetitions} completed repetitions, "
                    f"{summary.accepted_windows}/{summary.prediction_windows} accepted predictions\n"
                    f"Recognition and counter latency mean {metrics.mean_counter_ms:.3f} ms",
                    flush=True,
                )
    return 0

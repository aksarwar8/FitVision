"""Analyze one local upload with the shared pose, feature, and counter pipeline."""

import json
import logging
import subprocess
from collections.abc import Callable
from contextlib import ExitStack, contextmanager, suppress
from dataclasses import asdict, dataclass
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile
from time import perf_counter, perf_counter_ns

import imageio_ffmpeg

from .adaptive import AdaptiveRepCounter, AdaptiveRepEvent
from .exercises import PROFILES, load_profile
from .feature_io import feature_writer
from .features import FeatureExtractor, FrameFeatures
from .pipeline import RunMetrics, process_stream
from .pose import MediaPipePoseEstimator, PoseConfig
from .recognition.live import AutomaticCounter, CausalRecognizer, Prediction
from .render import draw_automatic_repetitions, draw_joint_angles, draw_repetitions
from .rep_io import repetition_writer, summary_writer
from .repetitions import Counter, RepCounter, RepEvent, SessionSummary
from .video import OpenCVSource, VideoInputError
from .workout_phase8 import Phase8Options, Phase8Workout
from .workout_v2 import V2Options, V2Result, V2Workout

LOGGER = logging.getLogger(__name__)
VIDEO_EXTENSIONS = ("mp4", "mov", "avi", "webm", "mkv", "m4v")
MAX_UPLOAD_MB = 75
MAX_DURATION_MS = 180_000
MAX_FRAMES = 6_000


class WorkoutError(RuntimeError):
    """An analysis error safe to display in the local application."""


@dataclass(frozen=True, slots=True)
class WorkoutAnalysis:
    exercise: str
    counting: str
    video: bytes
    features: list[FrameFeatures]
    repetitions: list[RepEvent]
    summary: SessionSummary
    metrics: RunMetrics
    elapsed_s: float
    incomplete_video: bool
    summary_csv: bytes
    repetitions_csv: bytes
    features_csv: bytes
    report_json: bytes
    v2: V2Result | None = None
    phase8: dict | None = None


def _matches_video_container(data: bytes | memoryview, extension: str) -> bool:
    header = bytes(data[:12])
    if extension == "avi":
        return header.startswith(b"RIFF") and header[8:12] == b"AVI "
    if extension in ("webm", "mkv"):
        return header.startswith(b"\x1a\x45\xdf\xa3")
    return header[4:8] in (b"ftyp", b"moov", b"mdat", b"wide", b"free", b"skip")


@contextmanager
def _encode_video(path: Path, width: int, height: int, fps: float, metrics: dict | None = None):
    """Send annotated frames to FFmpeg and check that it finalized the MP4."""
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-f", "rawvideo",
        "-pixel_format", "bgr24", "-video_size", f"{width}x{height}", "-framerate", str(fps),
        "-i", "pipe:0", "-an", "-vf",
        "scale=min(960\\,iw):min(960\\,ih):force_original_aspect_ratio=decrease:force_divisible_by=2",
        "-c:v", "libx264", "-threads", "2", "-preset", "veryfast", "-crf", "23",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path),
    ]
    with TemporaryFile() as stderr:
        started = perf_counter_ns() if metrics is not None else 0
        encoder = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                   stderr=stderr, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if metrics is not None:
            metrics["encoder_start_ms"] = (perf_counter_ns() - started) / 1e6
        try:
            yield encoder.stdin
            started = perf_counter_ns() if metrics is not None else 0
            encoder.stdin.close()
            if encoder.wait(timeout=30) != 0 or not path.is_file() or path.stat().st_size == 0:
                raise WorkoutError("The annotated video could not be encoded.")
            if metrics is not None:
                metrics["encoder_finalize_ms"] = (perf_counter_ns() - started) / 1e6
        except (BrokenPipeError, subprocess.TimeoutExpired) as exc:
            raise WorkoutError("The annotated video could not be encoded.") from exc
        finally:
            if encoder.poll() is None:
                encoder.kill()
            encoder.wait()
            with suppress(BrokenPipeError):
                encoder.stdin.close()
            if encoder.returncode:
                stderr.seek(0)
                LOGGER.warning("Video encoder exited with %d: %s", encoder.returncode,
                               stderr.read(1024).decode(errors="replace").strip())


def analyze_video(
    data: bytes | memoryview,
    extension: str,
    exercise: str,
    counting: str,
    pose_model: Path,
    recognition_model: Path | None = None,
    progress: Callable[[int, int | None], None] | None = None,
    *,
    options: V2Options | None = None,
    phase8: Phase8Options | None = None,
    workspace: Path | None = None,
    limits: tuple[int, int, int] | None = None,
    telemetry: dict | None = None,
) -> WorkoutAnalysis:
    """Return in-memory video and reports after closing and removing all temporary files."""
    if not data or len(data) > MAX_UPLOAD_MB * 1024**2 or extension not in VIDEO_EXTENSIONS:
        raise WorkoutError(f"Choose a supported video between 1 byte and {MAX_UPLOAD_MB} MB.")
    if not _matches_video_container(data, extension):
        raise WorkoutError("The uploaded file does not match its video format.")
    if exercise not in (*PROFILES, "auto") or counting not in ("fixed", "adaptive"):
        raise WorkoutError("Choose a supported exercise and counting mode.")
    if not pose_model.is_file():
        raise WorkoutError("The local pose model is missing. Follow the model setup in README.md.")

    def build_counter(label: str) -> Counter:
        profile = load_profile(label)
        return AdaptiveRepCounter(profile) if counting == "adaptive" else RepCounter(profile)

    predictions: list[dict] = []

    def record_prediction(prediction: Prediction, route: str) -> None:
        predictions.append({**asdict(prediction), "routed_label": route})

    automatic = None
    counter = None
    if exercise == "auto":
        if recognition_model is None or not recognition_model.is_file():
            raise WorkoutError("Automatic recognition requires a local Phase 4 checkpoint.")
        try:
            from .recognition.models import load_predictor
        except ImportError as exc:
            raise WorkoutError("Install the optional Phase 4 recognition dependencies to use automatic mode.") from exc
        predictor = load_predictor(recognition_model)
        automatic = AutomaticCounter(CausalRecognizer(predictor, predictor.confidence), build_counter,
                                     hold_ms=600, on_prediction=record_prediction)
    else:
        counter = build_counter(exercise)
    summary_source = automatic if automatic is not None else counter

    started = perf_counter()
    metrics = RunMetrics()
    features: list[FrameFeatures] = []
    repetitions: list[RepEvent] = []
    extensions = V2Workout(options) if options is not None and options.enabled else None
    movement = Phase8Workout(phase8, exercise, automatic) if phase8 is not None and phase8.enabled else None
    encoding = {} if extensions is not None or telemetry is not None else None
    frame_limit, duration_limit, pixel_limit = limits or (MAX_FRAMES, MAX_DURATION_MS, None)
    inference_samples = []
    decoded_ns = 0

    def capture_features(row, annotated):
        features.append(row)
        draw_joint_angles(annotated, row)

    with TemporaryDirectory(prefix="fitvision-", dir=workspace) as folder:
        directory = Path(folder)
        source_path = directory / f"upload.{extension}"
        source_path.write_bytes(data)
        output = directory / "annotated.mp4"
        try:
            with OpenCVSource(source_path) as source:
                info = source.file_info()
                if limits is not None:
                    dimensions = source.frame_dimensions()
                    if dimensions and dimensions[0] * dimensions[1] > pixel_limit:
                        raise WorkoutError("Video dimensions exceed the analysis limit.")

                def timed_decode():
                    nonlocal decoded_ns
                    iterator = iter(source.frames())
                    while True:
                        tick = perf_counter_ns()
                        frame = next(iterator, None)
                        decoded_ns += perf_counter_ns() - tick
                        if frame is None:
                            return
                        yield frame

                frames = timed_decode() if telemetry is not None else source.frames()
                first = next(frames)
                height, width = first.bgr.shape[:2]
                if pixel_limit is not None and width * height > pixel_limit:
                    raise WorkoutError("Video dimensions exceed the analysis limit.")

                def bounded_frames():
                    for frame in chain((first,), frames):
                        if (frame.index >= frame_limit
                                or frame.timestamp_ms - first.timestamp_ms >= duration_limit):
                            if limits is not None:
                                raise WorkoutError("Video exceeds the configured frame or duration limit.")
                            raise WorkoutError("Choose a clip under 3 minutes with at most 6,000 frames.")
                        if frame.bgr.shape != first.bgr.shape:
                            raise WorkoutError("Choose a video with a constant frame size.")
                        yield frame

                with ExitStack() as resources:
                    config = PoseConfig(pose_model)
                    init_started = perf_counter_ns()
                    estimator = resources.enter_context(MediaPipePoseEstimator(config, include_world=True)
                                                        if movement is not None and phase8.estimated_3d
                                                        else MediaPipePoseEstimator(config))
                    if telemetry is not None:
                        telemetry["pose_initialization_ms"] = (perf_counter_ns() - init_started) / 1e6
                    video_stream = resources.enter_context(_encode_video(output, width, height, info.fps, encoding))
                    if extensions is not None:
                        try:
                            extensions.open(resources)
                        except (ImportError, ValueError, OSError) as exc:
                            raise WorkoutError(f"Optional vision setup failed: {exc}") from exc
                    if movement is not None:
                        movement.open(resources, pose_model)

                    def consume(frame, pose, annotated):
                        if telemetry is not None:
                            inference_samples.append(pose.inference_ns / 1e6)
                            telemetry["visible_landmarks"] = telemetry.get("visible_landmarks", 0) + sum(
                                p.visibility is not None and p.visibility >= .5 and
                                (p.presence is None or p.presence >= .5) and 0 <= p.x <= 1 and 0 <= p.y <= 1
                                for p in pose.landmarks
                            )
                        if extensions is not None:
                            extensions.consume(frame, pose, annotated)
                        if movement is not None:
                            movement.consume(frame, pose, features[-1], annotated)
                        if automatic is not None:
                            draw_automatic_repetitions(annotated, automatic)
                        else:
                            draw_repetitions(annotated, counter)
                        if extensions is None and telemetry is None:
                            video_stream.write(memoryview(annotated).cast("B"))
                        else:
                            write_started = perf_counter_ns()
                            video_stream.write(memoryview(annotated).cast("B"))
                            if extensions is not None:
                                extensions.record("encoder_write", write_started)
                            if telemetry is not None:
                                telemetry["encoder_write_ms"] = telemetry.get("encoder_write_ms", 0.) + (
                                    perf_counter_ns() - write_started) / 1e6
                        if progress is not None and (frame.index == 0 or (frame.index + 1) % 15 == 0):
                            progress(frame.index + 1, info.frame_count)
                        return True

                    process_stream(bounded_frames(), estimator, consume, metrics,
                                   feature_extractor=FeatureExtractor(), consume_features=capture_features,
                                   rep_counter=counter, recognition=automatic, consume_rep=repetitions.append,
                                   prepare_preview=extensions.prepare_preview if extensions is not None else None)
        except VideoInputError as exc:
            raise WorkoutError("The uploaded video could not be opened or contains no decodable frames.") from exc

        elapsed_s = perf_counter() - started
        if telemetry is not None:
            import numpy as np

            telemetry.update(encoding)
            telemetry.update({"decode_ms": decoded_ns / 1e6, "pose_total_ms": metrics.inference_total_ns / 1e6,
                              "pose_p50_ms": float(np.percentile(inference_samples, 50)),
                              "pose_p95_ms": float(np.percentile(inference_samples, 95)),
                              "features_ms": metrics.feature_total_ns / 1e6,
                              "counter_ms": metrics.counter_total_ns / 1e6,
                              "landmark_slots": metrics.frames * 33})
        incomplete = info.frame_count is not None and metrics.frames < info.frame_count
        summary = summary_source.summary()
        event_type = AdaptiveRepEvent if counting == "adaptive" else RepEvent
        summary_path = directory / "session.csv"
        repetitions_path = directory / "repetitions.csv"
        features_path = directory / "features.csv"
        with (summary_writer(summary_path, summary_source),
              repetition_writer(repetitions_path, event_type) as write_rep,
              feature_writer(features_path) as write_feature):
            for repetition in repetitions:
                write_rep(repetition)
            for row in features:
                write_feature(row)
        report = {
            "exercise": exercise, "counting": counting, "session": asdict(summary),
            "repetitions": [asdict(rep) for rep in repetitions], "predictions": predictions,
            "processing": {
                "frames": metrics.frames, "frames_with_pose": metrics.frames_with_pose,
                "processing_fps": metrics.processing_fps, "mean_inference_ms": metrics.mean_inference_ms,
                "max_inference_ms": metrics.inference_max_ns / 1_000_000, "elapsed_s": elapsed_s,
                "reported_frames": info.frame_count, "incomplete_video": incomplete,
            },
        }
        extension_result = extensions.result(repetitions) if extensions is not None else None
        if extension_result is not None:
            extension_result.report["timing"].update(encoding)
            report["vision_extensions"] = extension_result.report
        phase8_result = movement.report(repetitions) if movement is not None else None
        if phase8_result is not None:
            report["movement_analysis"] = phase8_result
        return WorkoutAnalysis(
            exercise, counting, output.read_bytes(), features, repetitions, summary, metrics, elapsed_s,
            incomplete, summary_path.read_bytes(), repetitions_path.read_bytes(), features_path.read_bytes(),
            json.dumps(report, indent=2, allow_nan=False).encode("utf-8"),
            extension_result, phase8_result,
        )

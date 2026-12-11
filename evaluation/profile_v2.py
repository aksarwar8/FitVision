"""Profile complete FitVision analyses with isolated, repeatable runtime options."""

import argparse
import json
import platform
from dataclasses import replace
from pathlib import Path
from threading import Event, Thread
from time import perf_counter

import cv2
import psutil

from fitvision.equipment.sources import file_digest, write_json
from fitvision.workout import analyze_video
from fitvision.workout_v2 import V2Options


def profile(video: Path, model: Path, options: V2Options, exercise: str) -> dict:
    process = psutil.Process()
    baseline_rss = process.memory_info().rss
    peak_self, peak_encoder = baseline_rss, 0
    finished = Event()

    def sample():
        nonlocal peak_self, peak_encoder
        while not finished.is_set():
            peak_self = max(peak_self, process.memory_info().rss)
            for child in process.children():
                try:
                    if "ffmpeg" in child.name().lower():
                        peak_encoder = max(peak_encoder, child.memory_info().rss)
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
            finished.wait(.02)

    data = video.read_bytes()
    monitor = Thread(target=sample)
    monitor.start()
    start = perf_counter()
    try:
        result = analyze_video(data, video.suffix.lower().lstrip("."), exercise, "fixed", model, options=options)
        elapsed = perf_counter() - start
    finally:
        finished.set()
        monitor.join()
    report = result.v2.report
    return {
        "frames": result.metrics.frames, "fixed_reps": result.summary.repetitions,
        "frame_loop_fps": result.metrics.processing_fps, "full_analysis_fps": result.metrics.frames / elapsed,
        "full_seconds": elapsed, "peak_process_rss_mib": peak_self / 1024**2,
        "rss_above_start_mib": (peak_self - baseline_rss) / 1024**2,
        "peak_encoder_rss_mib": peak_encoder / 1024**2,
        "encoder_output_bytes": len(result.video), "stages": report["timing"],
        "foreground_frames": len(report["foreground"]),
        "foreground_detected_frames": sum(row["mean_person_confidence"] is not None for row in report["foreground"]),
        "pose_measurement_coverage": result.summary.measurement_coverage,
        "equipment_track_ids": len({row["track_id"] for row in report["tracks"]}),
        "confirmed_observations": sum(row["observed"] for row in report["tracks"]),
        "held_wrist_observations": sum(hand["observed"] for frame in report["associations"]
                                      for hand in frame["hands"]),
        "equipment_supported_reps": sum(row["equipment_evidence"] == "supported"
                                        for row in report["repetition_movement"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--pose", default=Path("models/pose_landmarker_lite.task"), type=Path)
    parser.add_argument("--segmentation", type=Path)
    parser.add_argument("--detector", action="append", default=[], metavar="SIZE=ONNX")
    parser.add_argument("--detector-evidence", choices=("fixture", "trained"))
    parser.add_argument("--exercise", default="squat")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--opencv-threads", type=int, default=2)
    parser.add_argument("--ort", action="store_true")
    args = parser.parse_args()
    if args.rounds < 1 or args.opencv_threads < 1 or (args.detector and args.detector_evidence is None):
        parser.error("Provide positive rounds/threads and an evidence label for each detector.")
    old = cv2.getNumThreads()
    cv2.setNumThreads(args.opencv_threads)
    settings = [("pose", V2Options(motion_details=True))]
    if args.segmentation:
        settings.append(("pose-segmentation", V2Options(segmentation_model=args.segmentation)))
    models = {}
    for model in args.detector:
        size_text, path_text = model.split("=", 1)
        size, path = int(size_text), Path(path_text)
        if size in models:
            parser.error("Use one ONNX file per input resolution.")
        models[size] = file_digest(path)
        base = V2Options(equipment_model=path, model_size=size)
        settings.append((f"opencv-{size}-every-frame", base))
        settings.append((f"opencv-{size}-every-3", replace(base, detection_interval=3)))
        if args.ort:
            for threads in (1, 2):
                settings.append((f"ort-{size}-{threads}-threads",
                                 replace(base, backend="ort", runtime_threads=threads)))
        if args.segmentation and size == 416:
            settings.append(("pose-equipment-segmentation",
                             replace(base, segmentation_model=args.segmentation, detection_interval=3)))
    results = {name: [] for name, _ in settings}
    try:
        for i in range(args.rounds):
            order = settings[i % len(settings):] + settings[:i % len(settings)]
            for name, options in order:
                results[name].append(profile(args.video, args.pose, options, args.exercise))
    finally:
        cv2.setNumThreads(old)
    report = {
        "video": args.video.name, "video_sha256": file_digest(args.video), "platform": platform.platform(),
        "cpu": platform.processor(), "opencv": cv2.__version__, "opencv_threads": args.opencv_threads,
        "detector_evidence": args.detector_evidence, "detector_sha256_by_size": models,
        "segmentation_sha256": file_digest(args.segmentation) if args.segmentation else None,
        "pose_sha256": file_digest(args.pose), "rounds": args.rounds, "results": results,
    }
    write_json(args.output, report)
    for name, observations in results.items():
        print(name, json.dumps([round(row["full_analysis_fps"], 2) for row in observations]))


if __name__ == "__main__":
    main()

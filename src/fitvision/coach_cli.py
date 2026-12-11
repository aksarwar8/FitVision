"""Opt into timestamped coaching feedback for a local recording or webcam."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from .coaching import CoachingConfig, MovementCoach, profiles_from_json
from .exercises import PROFILES
from .features import FeatureExtractor
from .pose import MediaPipePoseEstimator, PoseConfig
from .repetitions import RepCounter
from .video import OpenCVSource


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--video", type=Path)
    source.add_argument("--camera", type=int)
    parser.add_argument("--exercise", choices=PROFILES, required=True)
    parser.add_argument("--pose", type=Path, default=Path("models/pose_landmarker_lite.task"))
    parser.add_argument("--report", type=Path)
    parser.add_argument("--form-profiles", type=Path, help="JSON overrides keyed by exercise name.")
    parser.add_argument("--cooldown-ms", type=int, default=3500)
    parser.add_argument("--feedback-confidence", type=float, default=.73)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--audio", action="store_true", help="Play an asynchronous Windows notification sound.")
    args = parser.parse_args()
    if args.max_frames is not None and args.max_frames < 1:
        parser.error("--max-frames must be positive.")
    if args.report and args.report.exists():
        parser.error("Choose a new report path.")
    if args.audio:
        try:
            import winsound
        except ImportError:
            parser.error("--audio requires Windows.")

    def notify(finding):
        print(json.dumps(asdict(finding)), flush=True)
        if args.audio:
            winsound.PlaySound("SystemAsterisk", winsound.SND_ALIAS | winsound.SND_ASYNC)

    try:
        config = CoachingConfig(cooldown_ms=args.cooldown_ms, feedback_min_confidence=args.feedback_confidence)
        profiles = profiles_from_json(json.loads(args.form_profiles.read_text(encoding="utf-8"))) if args.form_profiles else None
        coach = MovementCoach(config, profiles=profiles, notify=notify)
    except (ValueError, TypeError, OSError) as exc:
        parser.error(str(exc))
    extractor, counter = FeatureExtractor(), RepCounter(PROFILES[args.exercise])
    repetitions = []
    try:
        with (OpenCVSource(args.video if args.video else args.camera) as frames,
              MediaPipePoseEstimator(PoseConfig(args.pose)) as estimator):
            for frame in frames.frames():
                pose = estimator.estimate(frame)
                height, width = frame.bgr.shape[:2]
                features = extractor.extract(frame.index, frame.timestamp_ms, pose.landmarks, width, height)
                coach.observe(args.exercise, features, pose, width, height)
                event = counter.update(features, pose.landmarks)
                if event is not None:
                    repetitions.append(event)
                if args.max_frames is not None and frame.index + 1 >= args.max_frames:
                    break
    except KeyboardInterrupt:
        pass
    if args.report:
        with args.report.open("x", encoding="utf-8") as report:
            json.dump(coach.report(repetitions), report, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()

"""Optional movement analysis adapter for the existing workout frame loop."""

from dataclasses import dataclass
from time import perf_counter_ns

import cv2
import numpy as np

from .coaching import CoachingConfig, MovementCoach
from .multi_pose import MediaPipeMultiPoseEstimator, MultiPersonAnalysis
from .pose import PoseConfig
from .workout_segments import Stillness, Timeline, WorkoutSegmenter


@dataclass(frozen=True, slots=True)
class Phase8Options:
    coach: bool = False
    estimated_3d: bool = False
    people: bool = False
    feedback_audio: bool = False

    @property
    def enabled(self) -> bool:
        return self.coach or self.estimated_3d or self.people


class Phase8Workout:
    def __init__(self, options: Phase8Options, exercise: str, automatic=None):
        self.options, self.exercise, self.automatic = options, exercise, automatic
        self.coach = MovementCoach(CoachingConfig(trajectory_3d=options.estimated_3d))
        self.segmenter = WorkoutSegmenter() if automatic is not None else None
        self.manual = Timeline()
        self.people = self.multi = None
        self.durations = []
        self.multi_durations = []
        self.latest_feedback = None
        self._still = Stillness() if automatic is not None else None
        self._last = None

    def open(self, stack, pose_model):
        if self.options.people:
            self.multi = stack.enter_context(MediaPipeMultiPoseEstimator(PoseConfig(pose_model),
                                                                         include_world=self.options.estimated_3d))
            self.people = MultiPersonAnalysis(
                self.exercise, coaching_config=self.coach.config,
                recognizer_factory=(lambda: self.automatic.recognizer.model) if self.automatic is not None else None)

    def consume(self, frame, pose, features, annotated):
        started = perf_counter_ns()
        time = frame.timestamp_ms
        h, w = frame.bgr.shape[:2]
        self._last = time
        if self.segmenter is not None:
            label = self.segmenter.update(time, self.automatic.prediction, self._still.update(features))
        else:
            label = self.exercise
            if not (self.options.coach or self.options.estimated_3d):
                self.manual.update(time, label)
        if self.options.coach or self.options.estimated_3d:
            sample = self.coach.observe(label, features, pose, w, h)
            if self.segmenter is None:
                manual_label = "rest" if sample.phase.label == "rest" else self.exercise
                self.manual.update(time, manual_label, sample.phase.confidence)
            if self.options.coach:
                cv2.putText(annotated, f"Phase: {sample.phase.label} | View: {sample.view.label}",
                            (12, max(18, h - 45)), cv2.FONT_HERSHEY_SIMPLEX, .53, (245, 235, 170), 2)
                if self.coach.feedback.history:
                    self.latest_feedback = self.coach.feedback.history[-1]
                if self.latest_feedback and time - self.latest_feedback.end_ms <= 2600:
                    message = self.latest_feedback.code.replace("_", " ")
                    cv2.putText(annotated, f"Review: {message}", (12, max(37, h - 20)),
                                cv2.FONT_HERSHEY_SIMPLEX, .53, (245, 235, 170), 2)
        if self.people is not None:
            people_started = perf_counter_ns()
            poses, _ = self.multi.estimate_people(frame)
            for track in self.people.update(frame, poses):
                if track.state != "confirmed" or not track.point.observed:
                    continue
                x1, y1, x2, y2 = map(int, track.point.box.xyxy)
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (255, 185, 70), 2)
                cv2.putText(annotated, f"Person {track.id}", (x1, max(16, y1 - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, .48, (255, 185, 70), 2)
            self.multi_durations.append((perf_counter_ns() - people_started) / 1e6)
        self.durations.append((perf_counter_ns() - started) / 1e6)

    def report(self, repetitions):
        from dataclasses import asdict

        timeline = self.segmenter.timeline if self.segmenter is not None else self.manual
        report = self.coach.report(repetitions) if self.options.coach or self.options.estimated_3d else {}
        report["exercise_timeline"] = [asdict(row) for row in timeline.result(self._last or 0)]
        report["people"] = self.people.report() if self.people is not None else {}
        report["feedback_audio"] = self.options.feedback_audio
        report["timing"] = {name: {"p50_ms": float(np.median(times)),
                                   "p95_ms": float(np.percentile(times, 95)), "frames": len(times)}
                            for name, times in (("phase8_total", self.durations), ("multi_person", self.multi_durations))
                            if times}
        return report

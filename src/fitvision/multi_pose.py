"""Experimental anonymous multi-person pose tracking using MediaPipe detections."""

from dataclasses import asdict, dataclass, field
from time import perf_counter_ns

import cv2
import numpy as np

from .coaching import CoachingConfig, MovementCoach
from .equipment import Box, Detection
from .exercises import PROFILES
from .features import FeatureExtractor
from .movement_geometry import point_confidence
from .pose import PoseConfig, PoseResult, media_landmarks
from .recognition.live import AutomaticCounter, CausalRecognizer
from .repetitions import RepCounter, RepEvent
from .tracking import EquipmentTracker, TrackConfig, assign
from .video import VideoFrame
from .workout_segments import Timeline


def person_geometry(pose: PoseResult, width: int, height: int) -> tuple[Box, float] | None:
    points = {p.index: p for p in pose.landmarks if point_confidence(p) >= .50 and 0 <= p.x <= 1 and 0 <= p.y <= 1}
    if len(points) < 6 or not ({11, 12, 23, 24} & points.keys()):
        return None
    pixels = np.array([(p.x * width, p.y * height) for p in points.values()])
    low, high = pixels.min(axis=0), pixels.max(axis=0)
    if min(high - low) < 5:
        return None
    pad = .10 * (high - low)
    return Box(max(0., low[0] - pad[0]), max(0., low[1] - pad[1]),
               min(width, high[0] + pad[0]), min(height, high[1] + pad[1])), float(np.median(
                   [point_confidence(p) for p in points.values()]))


class MediaPipeMultiPoseEstimator:
    """Use internal person detection in IMAGE mode, with identity assigned downstream."""

    def __init__(self, config: PoseConfig, max_people: int = 4, *, include_world: bool = False):
        if not 1 <= max_people <= 8:
            raise ValueError("Maximum people must be between one and eight.")
        self.config, self.max_people, self.task = config, max_people, None
        self.include_world = include_world

    def __enter__(self):
        if self.task is not None:
            raise RuntimeError("Multi-person estimator is already open.")
        if not self.config.model_path.is_file():
            raise FileNotFoundError(self.config.model_path)
        import mediapipe as mp

        self.mp = mp
        options = mp.tasks.vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(self.config.model_path),
                                              delegate=mp.tasks.BaseOptions.Delegate.CPU),
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            num_poses=self.max_people, min_pose_detection_confidence=self.config.detection_confidence,
            min_pose_presence_confidence=self.config.presence_confidence,
        )
        self.task = mp.tasks.vision.PoseLandmarker.create_from_options(options)
        return self

    def __exit__(self, *exc):
        if self.task is not None:
            task, self.task = self.task, None
            task.close()

    def estimate_people(self, frame: VideoFrame) -> tuple[tuple[PoseResult, ...], int]:
        if self.task is None:
            raise RuntimeError("Open the multi-person estimator before processing frames.")
        rgb = cv2.cvtColor(frame.bgr, cv2.COLOR_BGR2RGB)
        start = perf_counter_ns()
        result = self.task.detect(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb))
        inference = perf_counter_ns() - start
        world = (result.pose_world_landmarks or ()) if self.include_world else ()
        return tuple(PoseResult(media_landmarks(row), inference,
                                media_landmarks(world[i]) if i < len(world) else ())
                     for i, row in enumerate(result.pose_landmarks)), inference


@dataclass
class PersonHistory:
    extractor: FeatureExtractor
    counter: RepCounter | AutomaticCounter
    coach: MovementCoach
    exercise_timeline: Timeline = field(default_factory=Timeline)
    repetitions: list[RepEvent] = field(default_factory=list)
    observations: list[dict] = field(default_factory=list)
    observed_frames: int = 0


class MultiPersonAnalysis:
    def __init__(self, exercise: str, *, recognizer_factory=None, coaching_config=CoachingConfig(),
                 track_config=TrackConfig(mode="kalman", high_score=.50, low_score=.25)):
        if exercise not in PROFILES and (exercise != "auto" or recognizer_factory is None):
            raise ValueError("Each track needs a manual exercise or a recognition model.")
        self.exercise, self.recognizer_factory = exercise, recognizer_factory
        self.config, self.tracker = coaching_config, EquipmentTracker(track_config)
        self.people: dict[int, PersonHistory] = {}

    def _new_person(self):
        def make(label):
            return RepCounter(PROFILES[label])
        if self.exercise == "auto":
            predictor = self.recognizer_factory()
            counter = AutomaticCounter(CausalRecognizer(predictor, predictor.confidence), make, 600)
        else:
            counter = make(self.exercise)
        return PersonHistory(FeatureExtractor(), counter, MovementCoach(self.config))

    def update(self, frame: VideoFrame, poses: tuple[PoseResult, ...]):
        height, width = frame.bgr.shape[:2]
        accepted = [(pose, geometry) for pose in poses if (geometry := person_geometry(pose, width, height)) is not None]
        detections = tuple(Detection(box, 0, confidence) for _, (box, confidence) in accepted)
        tracks = self.tracker.update(frame.timestamp_ms, detections)
        observed = [track for track in tracks if track.point.observed]
        weights = np.asarray([[track.point.box.iou(det.box) for det in detections] for track in observed])
        matched = {observed[i].id: accepted[j][0] for i, j in assign(weights, .99)}
        for track in tracks:
            pose = matched.get(track.id)
            if track.id not in self.people:
                if track.state != "confirmed":
                    continue
                self.people[track.id] = self._new_person()
            person = self.people[track.id]
            data = pose or PoseResult((), 0)
            features = person.extractor.extract(frame.index, frame.timestamp_ms, data.landmarks, width, height)
            counter = person.counter
            if isinstance(counter, AutomaticCounter):
                event = counter.update(frame, data, features)
                label = counter.switch.label
            else:
                label = self.exercise
                event = counter.update(features, data.landmarks)
            movement = person.coach.observe(label, features, data, width, height)
            timeline_label = "unknown" if pose is None else "rest" if movement.phase.label == "rest" else label
            person.exercise_timeline.update(frame.timestamp_ms, timeline_label, movement.phase.confidence)
            if event is not None:
                person.repetitions.append(event)
            person.observed_frames += pose is not None
            person.observations.append({"timestamp_ms": frame.timestamp_ms, "state": track.state,
                                        "observed": pose is not None, "exercise": label,
                                        "xyxy": list(track.point.box.xyxy)})
        return tracks

    def report(self, target_id: int | None = None) -> dict:
        if target_id is not None and target_id not in self.people:
            raise ValueError("Choose an observed anonymous track from this run.")
        output = {}
        for i, person in self.people.items():
            if target_id is not None and i != target_id:
                continue
            movement = person.coach.report(person.repetitions)
            movement["exercise_timeline"] = [asdict(row) for row in person.exercise_timeline.result(
                person.observations[-1]["timestamp_ms"])]
            output[str(i)] = {"observed_frames": person.observed_frames, "track": person.observations,
                              "counter": asdict(person.counter.summary()), "repetitions": len(person.repetitions),
                              "movement": movement}
        return output

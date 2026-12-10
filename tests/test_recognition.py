import numpy as np
import pytest

from fitvision.features import FrameFeatures, LANDMARK_COUNT
from fitvision.pose import PoseResult
from fitvision.recognition.live import AutomaticCounter, CausalRecognizer, ExerciseSwitch, Prediction
from fitvision.recognition.sequence import CLASSES, FEATURE_COUNT, FeatureScale, WindowSpec
from fitvision.repetitions import Phase, RepEvent, SessionSummary
from fitvision.video import VideoFrame


class StubModel:
    spec = WindowSpec(3, 100, 1, 125)
    min_coverage = 0.5

    def __init__(self):
        self.result = [0.91, 0.03, 0.03, 0.03]
        self.calls = 0

    def probabilities(self, windows):
        self.calls += 1
        return np.array([self.result], dtype=np.float32)


def test_streaming_recognizer_abstains_on_missing_or_low_confidence():
    model = StubModel()
    recognizer = CausalRecognizer(model, smoothing_ms=0)
    missing = np.full(FEATURE_COUNT, np.nan, dtype=np.float32)
    ready = np.ones_like(missing)
    assert recognizer.observe(0, missing) is None
    assert recognizer.observe(100, missing) is None
    prediction = recognizer.observe(200, ready)
    assert prediction.label == "unknown" and model.calls == 0
    prediction = recognizer.observe(300, ready)
    assert prediction.label == "bicep-curl"
    model.result = [0.3, 0.3, 0.2, 0.2]
    assert recognizer.observe(400, ready).label == "unknown"
    assert recognizer.observe(1400, ready).label == "unknown"


def test_smoothing_rejects_a_conflicting_top_class_until_it_persists():
    model = StubModel()
    recognizer = CausalRecognizer(model, confidence=0.5, smoothing_ms=250)
    vector = np.ones(FEATURE_COUNT, dtype=np.float32)
    for timestamp in (0, 100, 200):
        prediction = recognizer.observe(timestamp, vector)
    assert prediction.label == "bicep-curl"
    model.result = [0.03, 0.91, 0.03, 0.03]
    assert recognizer.observe(300, vector).label == "unknown"
    for timestamp in (400, 500, 600, 700):
        prediction = recognizer.observe(timestamp, vector)
    assert prediction.label == "squat"


def test_skipped_windows_break_the_switch_hold_and_long_gaps_clear_the_route():
    model = StubModel()
    model.min_coverage = 0.25
    recognizer = CausalRecognizer(model)
    switch = ExerciseSwitch(150)
    row = np.ones(FEATURE_COUNT, dtype=np.float32)

    def observe(timestamp):
        prediction = recognizer.observe(timestamp, row)
        return prediction, prediction is not None and switch.observe(prediction, locked=False)

    for timestamp in (0, 100, 200):
        prediction, changed = observe(timestamp)
    assert prediction.label == "bicep-curl" and not changed
    prediction, changed = observe(400)
    assert prediction.label == "bicep-curl" and not prediction.continuous and not changed
    assert not observe(500)[1]
    assert observe(600)[1] and switch.label == "bicep-curl"
    prediction, changed = observe(1400)
    assert prediction.label == "unknown" and not prediction.is_window
    assert changed and switch.label == "unknown"


def test_switch_requires_hold_and_preserves_active_exercise_during_rep():
    switch = ExerciseSwitch(150)

    def observe(timestamp, label, locked=False):
        return switch.observe(Prediction(timestamp, label, 0.9, 1), locked=locked)

    assert not observe(0, "squat")
    assert observe(200, "squat")
    assert not observe(300, "shoulder-press", True)
    assert not observe(550, "shoulder-press", True)
    assert switch.label == "squat"
    assert not observe(590, "unknown", True)
    assert not observe(620, "shoulder-press")
    assert observe(810, "shoulder-press")
    assert not observe(820, "idle-other")
    assert observe(1000, "idle-other")
    assert switch.label == "idle-other"


def test_automatic_counter_finishes_original_rep_before_routing_new_exercise():
    labels = {0: "squat", 100: "squat", 200: "bicep-curl", 300: "bicep-curl", 400: "bicep-curl"}

    class Recognizer:
        def observe(self, timestamp, row):
            return Prediction(timestamp, labels[timestamp], 0.9, 1)

    class Counter:
        primary_angle = 90

        def __init__(self, label):
            self.label = label
            self.times = []

        def update(self, features, landmarks):
            self.times.append(features.timestamp_ms)
            if self.label == "squat" and features.timestamp_ms == 300:
                return RepEvent(
                    exercise=self.label, repetition=1, measurement_side="left", primary_joint="hip",
                    secondary_joint="knee", start_ms=100, turnover_ms=200, end_ms=300,
                    duration_ms=200, contraction_ms=100, return_ms=100, min_angle_deg=70,
                    max_angle_deg=160, range_of_motion_deg=90, secondary_min_deg=None,
                    secondary_max_deg=None, secondary_range_of_motion_deg=None, mean_asymmetry_deg=None,
                    asymmetry_samples=0, valid_frames=3, observed_frames=3, measurement_coverage=1,
                )
            return None

        def summary(self):
            active = self.label == "squat" and self.times[-1:] in ([100], [200])
            return SessionSummary(self.label, "auto", None, None, 0, 0, None, 0, 0, 0,
                                  Phase.CONTRACTING if active else Phase.EXTENDED, active, None, None)

    counters = {}

    def factory(label):
        counters[label] = Counter(label)
        return counters[label]

    auto = AutomaticCounter(Recognizer(), factory, hold_ms=0)
    events = []
    routes = []
    for i, timestamp in enumerate(labels):
        frame = VideoFrame(i, timestamp, np.zeros((32, 64, 3), dtype=np.uint8))
        features = FrameFeatures(i, timestamp, {}, (False,) * LANDMARK_COUNT, {})
        event = auto.update(frame, PoseResult((), 0), features)
        routes.append(auto.switch.label)
        if event is not None:
            events.append(event)
    assert routes == ["squat", "squat", "squat", "bicep-curl", "bicep-curl"]
    assert counters["squat"].times == [100, 200, 300]
    assert counters["bicep-curl"].times == [400]
    assert [(event.exercise, event.repetition) for event in events] == [("squat", 1)]
    assert auto.summary().classification_coverage == 1


@pytest.mark.parametrize(("kind", "expected"), [("gru", 11844), ("cnn", 19524), ("logistic", 884)])
def test_checkpoint_loads_on_cpu_with_valid_probability_dimensions(tmp_path, kind, expected):
    torch = pytest.importorskip("torch")
    from fitvision.recognition.models import build_model, load_predictor, metadata

    spec = WindowSpec()
    x = np.ones((2, spec.frames, FEATURE_COUNT), dtype=np.float32)
    payload = metadata(kind, spec, FeatureScale.fit(x), 0.25)
    if kind == "logistic":
        payload.update(weight=torch.zeros((len(CLASSES), FEATURE_COUNT * 5)), bias=torch.zeros(len(CLASSES)))
        payload["confidence"] = 0.72
    else:
        module = build_model(kind, 32, 0.2)
        logits = module(torch.zeros((2, spec.frames, FEATURE_COUNT * 2)))
        assert logits.device.type == "cpu"
        assert logits.shape == (2, len(CLASSES))
        payload.update(state=module.state_dict(), hidden=32, dropout=0.2)
    path = tmp_path / "model.pt"
    torch.save(payload, path)
    model = load_predictor(path)
    probabilities = model.probabilities(x)
    assert model.parameters == expected
    assert model.confidence == (0.72 if kind == "logistic" else 0.6)
    assert probabilities.shape == (2, len(CLASSES))
    np.testing.assert_allclose(probabilities.sum(axis=1), 1, atol=1e-6)
    with pytest.raises(ValueError, match="window dimensions"):
        model.probabilities(x[:, :-1])


def test_evaluation_reports_abstentions_as_missed_classes():
    pytest.importorskip("torch")
    pytest.importorskip("sklearn")
    from fitvision.recognition.training import classification_report

    result = classification_report(
        np.arange(4), np.eye(4), np.array([1, 1, 1, 0]), confidence=0.6, min_coverage=0.25
    )
    assert result["coverage"] == result["accuracy"] == result["macro_f1"] == 0.75
    assert result["forced_accuracy"] == 1
    assert result["confusion_matrix"][3][4] == 1

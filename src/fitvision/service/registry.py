"""Content-verified deployment model registry with explicit experimental opt-in."""
from dataclasses import dataclass
from hashlib import file_digest
import json
import os
from pathlib import Path
import re
from threading import Lock


POSE_ID = "mediapipe-lite-v1"
POSE_SHA = "59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a"


def sha256_file(path):
    with path.open("rb") as fh:
        return file_digest(fh, "sha256").hexdigest()


@dataclass(frozen=True, slots=True)
class Model:
    id: str
    kind: str
    version: str
    status: str
    path: Path
    sha256: str
    source: str
    license: str
    configuration: dict
    evaluation: dict
    gates: dict

    def __post_init__(self):
        if (not re.fullmatch(r"[a-z0-9][a-z0-9._-]{0,80}", self.id) or
                not re.fullmatch(r"[0-9a-f]{64}", self.sha256) or not self.version or
                self.kind not in {"pose", "recognition", "equipment"} or
                self.status not in {"stable", "experimental"} or
                not self.source.startswith("https://") or not self.license):
            raise ValueError("Invalid registry model metadata.")
        if self.status == "stable" and not (
            self.gates and all(value is True for value in self.gates.values()) and self.evaluation
        ):
            raise ValueError("Stable entries require passed named gates and recorded evaluation.")

    def verify(self):
        return sha256_file(self.path) == self.sha256

    def public(self, available):
        return {"id": self.id, "version": self.version, "kind": self.kind, "status": self.status,
                "sha256": self.sha256, "available": available, "source": self.source, "license": self.license,
                "configuration": self.configuration, "evaluation": self.evaluation, "promotion_gates": self.gates}


def shipped_models():
    return (
        Model(POSE_ID, "pose", "1", "stable",
              Path(os.getenv("FITVISION_POSE_MODEL", "models/pose_landmarker_lite.task")), POSE_SHA,
              "https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker",
              "Upstream MediaPipe model terms", {"delegate": "cpu", "mode": "video"},
              {"historical": "V1 byte-identical regression, Phase 10 independent pose study",
               "report": "evaluation/results/phase10_pose.json"},
              {"v1_legacy_regression": True, "released_baseline": True}),
        Model("v1-logistic", "recognition", "1", "experimental",
              Path(os.getenv("FITVISION_RECOGNITION_MODEL", "artifacts/phase4/models/logistic.pt")),
              "4fe117a0feab6327b2c997ad5d19d135c314a2c9e4c15e5fa257d10034501bb6",
              "https://zenodo.org/records/7672767", "Local FitVision experiment on MM-Fit RGB",
              {"window_mode": "causal"}, {"report": "evaluation/results/phase10_recognition.json",
                                       "phase10_source_holdout_macro_f1": .2794044},
              {"external_generalization": False}),
        Model("v2-equipment-nano", "equipment", "2.0.0-rc1", "experimental",
              Path(os.getenv("FITVISION_EQUIPMENT_MODEL", "models/equipment.onnx")),
              "ef93a03532c874b56b7d3c42acb059fe018a14824b8b7e0ca0e256e3f2303c3e",
              "https://huggingface.co/LibreYOLO/LibreYOLOXn", "Apache-2.0 base weights; local fit and provenance rules apply",
              {"size": 320, "backend": "ort", "threads": 2, "confidence": .05, "nms": .30},
              {"report": "docs/REAL_VALIDATION.md"}, {"independent_precision": False}),
    )


class Registry:
    def __init__(self, models, default_pose=POSE_ID):
        models = tuple(models)
        self.models = {entry.id: entry for entry in models}
        if len(models) != len(self.models):
            raise ValueError("Duplicate registry identifiers.")
        default = self.models.get(default_pose)
        if default is None or default.kind != "pose" or default.status != "stable":
            raise ValueError("The default must be a stable pose model.")
        self.default_pose = default
        self._verified = {}
        self._lock = Lock()

    @classmethod
    def load(cls, config=None):
        if config is None:
            return cls(shipped_models())
        data=json.loads(config.read_text(encoding="utf-8"))
        if data.get("schema") != 1:
            raise ValueError("Unsupported registry schema.")
        return cls((Model(**{**row, "path": (config.parent / row["path"]).resolve()}) for row in data["models"]),
                   data["default_pose"])

    def available(self, model):
        try:
            stat = model.path.stat()
            key = (stat.st_mtime_ns, stat.st_size)
            with self._lock:
                current = self._verified.get(model.id)
                if current is None or current[0] != key:
                    self._verified[model.id] = key, model.verify()
                return self._verified[model.id][1]
        except OSError:
            return False

    def choose(self, identity, kind, allow_experimental):
        model = self.models.get(identity)
        if model is None or model.kind != kind:
            raise LookupError("Unknown model for the requested analysis stage.")
        if model.status == "experimental" and not allow_experimental:
            raise PermissionError("Experimental models require explicit opt-in.")
        if not self.available(model):
            raise FileNotFoundError("Selected checkpoint is missing or has a different SHA-256.")
        return model

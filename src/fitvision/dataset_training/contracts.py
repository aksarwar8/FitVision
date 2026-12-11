"""Source/subject-safe versioning, artifact integrity and evaluation locks."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re

from fitvision.equipment.sources import file_digest, read_json, write_json

ROLES = ("train", "validation", "calibration", "test")
RECORD_FIELDS = ("item_id", "source_group", "subject_group", "role", "media_sha256",
                 "annotation_sha256", "status", "rights", "provenance")


def canonical_digest(value) -> str:
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
                             allow_nan=False).encode("utf-8")).hexdigest()


def validated_records(rows):
    """Each recording, subject and exact-media group is assigned one role."""
    if not isinstance(rows, list) or not rows:
        raise ValueError("A dataset version needs a nonempty manifest.")
    memberships = {}
    ids = set()
    for row in rows:
        if not isinstance(row, dict) or any(not isinstance(row.get(k), str) or not row[k].strip() for k in RECORD_FIELDS):
            raise ValueError("Each record needs identity, verified media/labels and source rights.")
        name = row["item_id"]
        if name in ids or row["role"] not in ROLES or row["status"] != "reviewed":
            raise ValueError(f"Draft, duplicate or invalid role: {name}")
        if not row["provenance"].startswith("https://"):
            raise ValueError(f"Missing authoritative provenance: {name}")
        ids.add(name)
        for key in ("media_sha256", "annotation_sha256"):
            if not re.fullmatch("[0-9a-f]{64}", row[key]):
                raise ValueError(f"Expected canonical SHA-256 for {key}: {name}")
        for key in ("source_group", "subject_group", "media_sha256"):
            if memberships.setdefault((key, row[key]), row["role"]) != row["role"]:
                raise ValueError(f"Cross-role leakage for {key}: {row[key]}")
    return sorted(rows, key=lambda row: row["item_id"])


def dataset_version(rows):
    audited = validated_records(rows)
    return {"version": canonical_digest(audited),
            "counts": dict(Counter(row["role"] for row in audited)),
            "groups": {role: len({row["source_group"] for row in audited if row["role"] == role}) for role in ROLES}}


def check_artifacts(path_digests):
    for path, digest in path_digests.items():
        if file_digest(Path(path)) != digest:
            raise ValueError(f"Frozen input changed: {path}")


def freeze_policy(output: Path, *, dataset: dict, policy: Path, selection: dict, artifacts: dict):
    if not artifacts or not selection:
        raise ValueError("Freeze model and calibration artifacts before test.")
    check_artifacts(artifacts)
    frozen = {"schema": 1, "dataset": dataset, "policy_sha256": file_digest(policy),
              "selection": selection, "artifacts": artifacts,
              "stage": "model_and_calibration_frozen"}
    write_json(output, frozen)
    return frozen


def verify_lock(lock_path: Path, dataset: dict, policy: Path, *, artifact_paths=None):
    saved = read_json(lock_path)
    if (saved.get("schema") != 1 or saved.get("dataset") != dataset
            or saved.get("stage") != "model_and_calibration_frozen"
            or saved.get("policy_sha256") != file_digest(policy)):
        raise ValueError("The lock does not match the dataset and preregistered policy.")
    artifacts = saved["artifacts"]
    if artifact_paths is not None and set(artifacts) != set(artifact_paths):
        raise ValueError("Only lock-listed model artifacts may be scored.")
    check_artifacts(artifacts)
    return saved


def verify_window_roles(roles):
    """Independently validate group and subject isolation after joining window archives."""
    seen = {}
    for role, data in roles.items():
        if role not in ROLES:
            raise ValueError(f"Unknown role: {role}")
        for field in ("subject", "source"):
            for key in set(data[field]):
                if not key or seen.setdefault((field, key), role) != role:
                    raise ValueError(f"Missing or leaking {field}: {key!r}")

"""Acquire approved MM-Fit RGB recordings and plan grouped frame extraction."""

import hashlib
import json
import random
import re
import shutil
import urllib.request
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2

from fitvision.video import OpenCVSource

SPLITS = ("train", "val", "test")
MMFIT = "https://zenodo.org/records/7672767"
SAFE_ID = re.compile(r"[a-z0-9][a-z0-9_-]*")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path: Path, value) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def file_digest(path: Path, algorithm: str = "sha256") -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, algorithm).hexdigest()


def download_mmfit(recording: str, md5: str, output: Path) -> None:
    """Download a named file from the CC BY 4.0 RGB release and verify publisher MD5."""
    if not re.fullmatch(r"w\d{2}", recording) or not re.fullmatch(r"[a-f0-9]{32}", md5):
        raise ValueError("Supply a Zenodo recording ID and its published lowercase MD5.")
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    url = f"{MMFIT}/files/{recording}_rgb.mp4?download=1"
    with NamedTemporaryFile(dir=output.parent, delete=False) as stream:
        partial = Path(stream.name)
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                shutil.copyfileobj(response, stream, length=1024 * 1024)
            stream.close()
            if file_digest(partial, "md5") != md5:
                raise ValueError(f"Download checksum mismatch for {url}")
            # Exclusive creation guards against a simultaneous run.
            output.hardlink_to(partial)
        finally:
            stream.close()
            partial.unlink()


def assign_groups(groups: set[str], seed: int) -> dict[str, str]:
    if len(groups) < len(SPLITS):
        raise ValueError("Need at least three independent source groups.")
    shuffled = sorted(groups)
    random.Random(seed).shuffle(shuffled)
    held_out = max(1, round(len(groups) * 0.15))
    return {group: split for split, members in zip(
        SPLITS, (shuffled[2 * held_out:], shuffled[:held_out], shuffled[held_out:2 * held_out])
    ) for group in members}


def plan_sources(inventory: Path, output: Path, seed: int) -> None:
    """Freeze source IDs, content hashes, permissions, and splits before extraction."""
    rows = read_json(inventory)
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected a nonempty JSON list of source records.")
    ids, hashes = set(), set()
    sources = []
    for row in rows:
        source_id, group = row["source_id"], row["group"]
        if not SAFE_ID.fullmatch(source_id) or not SAFE_ID.fullmatch(group) or source_id in ids:
            raise ValueError(f"Use unique lowercase source IDs and valid group IDs: {source_id}, {group}")
        if any(not isinstance(row[key], str) or not row[key].strip()
               for key in ("video", "license", "provenance")):
            raise ValueError(f"Missing video, license or provenance for {source_id}.")
        start, stop = row.get("start_ms", 0), row.get("stop_ms")
        if type(start) is not int or start < 0 or (
            stop is not None and (type(stop) is not int or stop <= start)
        ):
            raise ValueError(f"Invalid video interval for {source_id}.")
        video = (inventory.parent / row["video"]).resolve(strict=True)
        digest = file_digest(video)
        if digest in hashes:
            raise ValueError(f"Duplicate source video: {video}")
        hashes.add(digest)
        ids.add(source_id)
        sources.append({**row, "video": str(video), "video_sha256": digest})
    assigned = [row.get("split") for row in sources]
    if any(split is not None for split in assigned):
        if set(assigned) != set(SPLITS):
            raise ValueError("Explicit assignments must cover all three splits.")
    else:
        by_group = assign_groups({row["group"] for row in sources}, seed)
        for row in sources:
            row["split"] = by_group[row["group"]]
    check_groups(sources)
    write_json(output, {"seed": seed, "sources": sources})


def check_groups(rows: list[dict]) -> None:
    memberships = {}
    for row in rows:
        split = row["split"]
        if split not in SPLITS:
            raise ValueError(f"Unknown split: {split}")
        for key in ("group", "source_id", "video_sha256"):
            if memberships.setdefault((key, row[key]), split) != split:
                raise ValueError(f"{key} {row[key]} crosses dataset splits.")


def extract_frames(plan: Path, output: Path, interval_ms: int) -> None:
    if interval_ms < 1:
        raise ValueError("Frame interval must be positive.")
    sources = read_json(plan)["sources"]
    check_groups(sources)
    for row in sources:
        if file_digest(Path(row["video"])) != row["video_sha256"]:
            raise ValueError(f"Source changed since the split plan was frozen: {row['video']}")
    output.mkdir(parents=True, exist_ok=False)
    for split in SPLITS:
        (output / split).mkdir()
    records = []
    exact: dict[bytes, tuple[str, str]] = {}
    for row in sources:
        split, source_id = row["split"], row["source_id"]
        start, stop = row.get("start_ms", 0), row.get("stop_ms")
        next_ms = start
        retained = 0
        with OpenCVSource(Path(row["video"])) as source:
            for frame in source.frames():
                if stop is not None and frame.timestamp_ms >= stop:
                    break
                if frame.timestamp_ms < next_ms:
                    continue
                next_ms = start + ((frame.timestamp_ms - start) // interval_ms + 1) * interval_ms
                name = f"{source_id}__{frame.index:08d}.png"
                digest = hashlib.sha256(str(frame.bgr.shape).encode() + frame.bgr.tobytes()).digest()
                if digest in exact:
                    previous_split, previous_name = exact[digest]
                    if previous_split != split:
                        raise ValueError(f"Duplicate frame across splits: {previous_name}, {name}")
                    continue
                exact[digest] = split, name
                if not cv2.imwrite(str(output / split / name), frame.bgr):
                    raise OSError(f"Could not write {name}")
                records.append({"name": name, "frame": frame.index, "timestamp_ms": frame.timestamp_ms,
                                **{key: row[key] for key in (
                                    "split", "group", "source_id", "video_sha256", "license", "provenance"
                                )},
                                **{key: row[key] for key in ("view", "venue") if key in row}})
                retained += 1
        if not retained:
            raise ValueError(f"No unique frames retained from {source_id}.")
    write_json(output / "frames.json", records)

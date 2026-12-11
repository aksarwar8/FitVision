"""Local-first API configuration and bounded resource policy."""
from dataclasses import dataclass
import os
from pathlib import Path
from tempfile import gettempdir
from urllib.parse import urlsplit


@dataclass(frozen=True, slots=True)
class Settings:
    storage: Path = Path(gettempdir()) / "fitvision-service"
    registry: Path | None = None
    workers: int = 1
    waiting: int = 3
    retained: int = 32
    upload_bytes: int = 75 * 1024**2
    artifact_bytes: int = 128 * 1024**2
    max_pixels: int = 1920 * 1080
    max_frames: int = 6000
    duration_ms: int = 180_000
    timeout_s: float = 180
    upload_timeout_s: float = 30
    ttl_s: float = 3600
    launch_retries: int = 1
    cv_threads: int = 2
    worker_rss_bytes: int = 1024 * 1024**2
    origins: tuple[str, ...] = ()
    token: str | None = None

    def __post_init__(self):
        from math import isfinite

        if not (1 <= self.workers <= 8 and 0 <= self.waiting <= 128 and
                self.workers + self.waiting <= self.retained <= 512 and 0 <= self.launch_retries <= 3 and
                1 <= self.cv_threads <= 16):
            raise ValueError("Invalid worker, queue, retention, retry or thread configuration.")
        if not (0 < self.upload_bytes <= 75 * 1024**2 and 0 < self.artifact_bytes <= 512 * 1024**2 and
                0 < self.max_frames <= 6000 and 0 < self.max_pixels <= 7680 * 4320 and
                0 < self.duration_ms <= 180_000 and 64 * 1024**2 <= self.worker_rss_bytes <= 8 * 1024**3):
            raise ValueError("Invalid upload, output or decode budget.")
        if any(not isfinite(x) or x <= 0 for x in (self.timeout_s, self.upload_timeout_s, self.ttl_s)):
            raise ValueError("Timeouts and TTL must be finite and positive.")
        for origin in self.origins:
            url = urlsplit(origin)
            if url.scheme not in {"http", "https"} or not url.netloc or url.username is not None or (
                url.path or url.query or url.fragment or "*" in origin
            ):
                raise ValueError("CORS requires an explicit HTTP(S) origin without a path.")
        if self.token is not None and (len(self.token) < 24 or not self.token.isascii()):
            raise ValueError("Use an ASCII shared token of at least 24 characters.")

    @classmethod
    def from_env(cls):
        paths = {"storage": "FITVISION_API_STORAGE", "registry": "FITVISION_API_REGISTRY"}
        env = {key: Path(os.environ[name]) for key, name in paths.items() if os.environ.get(name)}
        fields = ("workers", "waiting", "retained", "upload_bytes", "artifact_bytes", "max_pixels",
                  "max_frames", "duration_ms", "timeout_s", "upload_timeout_s", "ttl_s", "launch_retries", "cv_threads",
                  "worker_rss_bytes")
        for name in fields:
            value = os.environ.get(f"FITVISION_API_{name.upper()}")
            if value is not None:
                env[name] = float(value) if name.endswith("_s") else int(value)
        origins = tuple(s.strip() for s in os.getenv("FITVISION_API_ORIGINS", "").split(",") if s.strip())
        return cls(**env, origins=origins, token=os.getenv("FITVISION_API_TOKEN") or None)

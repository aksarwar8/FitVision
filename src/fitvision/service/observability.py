"""Process-local metrics, bounded labels and JSON operational logs."""
import json
import logging

import psutil
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest


def event(logger, name, **fields):
    logger.info(json.dumps({"event": name, **fields}, separators=(",", ":"), allow_nan=False))


log = logging.getLogger("uvicorn.error")


class Metrics:
    def __init__(self):
        self.registry = CollectorRegistry()
        config = {"registry": self.registry}
        self.jobs = Counter("fitvision_jobs", "Jobs reaching terminal state", ("state",), **config)
        self.retries = Counter("fitvision_launch_retries", "Retried worker launch failures", **config)
        self.queue = Gauge("fitvision_queue_depth", "Committed jobs waiting for a worker", **config)
        self.running = Gauge("fitvision_active_jobs", "Jobs assigned to local workers", **config)
        self.processing = Histogram("fitvision_job_processing_seconds", "Worker wall time",
                                    buckets=(.2,.5,1,2,3,5,10,20,40,90,180,360), **config)
        self.wait = Histogram("fitvision_job_queue_seconds", "Time from upload commit to worker admission",
                              buckets=(.02,.1,.25,.5,1,2,5,10,30,60,180), **config)
        self.fps = Histogram("fitvision_job_frame_loop_fps", "Frame-loop throughput per successful job",
                             buckets=(5,10,15,20,30,45,60,90,120,200), **config)
        self.stage = Histogram("fitvision_stage_seconds", "Selected aggregate stages per job", ("stage",),
                               buckets=(.001,.005,.01,.025,.05,.1,.2,.5,1,2,5,10,30,120), **config)
        self.frames = Counter("fitvision_frames", "Frames across completed jobs", ("coverage",), **config)
        self.landmarks = Counter("fitvision_landmarks", "Primary pose landmark slots", ("coverage",), **config)
        self.pred = Counter("fitvision_recognition_predictions", "Recognition windows by decision", ("decision",), **config)
        self.confidence = Histogram("fitvision_prediction_confidence", "Finite confidence for recognition windows",
                                     buckets=(.1,.25,.4,.55,.7,.8,.9,.95,1), **config)
        self.cpu = Gauge("fitvision_host_cpu_percent", "Host CPU utilization", **config)
        self.memory = Gauge("fitvision_api_rss_bytes", "API supervisor RSS", **config)
        self.worker_memory = Histogram("fitvision_job_child_peak_rss_bytes", "Sampled worker and encoder peak RSS",
                                       buckets=tuple(m*1024**2 for m in (64,128,256,512,768,1024,1536,2048)), **config)
        self.worker_cpu = Counter("fitvision_worker_cpu_seconds", "Sampled completed job worker and encoder CPU seconds", **config)

    def record(self, result, outcome):
        processing = result["processing"]
        timing = result["telemetry"]
        count = processing["frames"]
        with_pose = processing["frames_with_pose"]
        self.frames.labels("with_pose").inc(with_pose)
        self.frames.labels("missing_pose").inc(count-with_pose)
        valid = timing.get("visible_landmarks", 0)
        self.landmarks.labels("visible").inc(valid)
        self.landmarks.labels("missing").inc(timing["landmark_slots"]-valid)
        self.fps.observe(processing["processing_fps"])
        for key in ("pose_initialization_ms", "decode_ms", "pose_total_ms", "features_ms", "counter_ms",
                    "encoder_start_ms", "encoder_finalize_ms", "encoder_write_ms"):
            if key in timing:
                self.stage.labels(key.removesuffix("_ms")).observe(timing[key]/1000)
        for item in result.get("predictions", ()):
            if not item.get("is_window", True):
                continue
            self.pred.labels("abstained" if item["label"] == "unknown" else "accepted").inc()
            if item["confidence"] is not None:
                self.confidence.observe(item["confidence"])
        if outcome.peak_rss_bytes:
            self.worker_memory.observe(outcome.peak_rss_bytes)
        if outcome.cpu_seconds:
            self.worker_cpu.inc(outcome.cpu_seconds)

    def render(self):
        self.cpu.set(psutil.cpu_percent())
        self.memory.set(psutil.Process().memory_info().rss)
        return generate_latest(self.registry)

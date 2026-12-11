"""Bounded local job admission, isolated execution and temporary artifact lifetime."""
from collections import deque
from contextlib import suppress
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import secrets
import shutil
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Condition, Event, Thread
from time import monotonic, time

import psutil

from .observability import event, log

TERMINAL = frozenset({"succeeded", "failed", "cancelled", "timed_out"})
ARTIFACTS = {"video":"annotated.mp4", "report":"report.json", "summary":"summary.csv",
             "repetitions":"repetitions.csv", "features":"features.csv", "tracks":"tracks.csv", "movement":"movement.csv"}


class Busy(RuntimeError):
    """Queue or retained-job capacity reached."""


@dataclass(slots=True)
class Job:
    id: str
    folder: Path
    request_id: str
    created: float = field(default_factory=time)
    status: str = "uploading"
    reason: str | None = None
    frames: int = 0
    total: int | None = None
    attempts: int = 0
    enqueued: float | None = None
    finished: float | None = None
    downloads: int = 0
    runtime: dict = field(default_factory=dict)
    stop: Event = field(default_factory=Event, repr=False)


@dataclass(frozen=True, slots=True)
class Outcome:
    status: str
    reason: str | None = None
    frames: int = 0
    peak_rss_bytes: int = 0
    cpu_seconds: float = 0.


def read_payload(path):
    with suppress(FileNotFoundError, PermissionError, json.JSONDecodeError):
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def kill_process(process):
    if os.name == "nt":
        root = Path(os.environ.get("SystemRoot", r"C:\Windows"))
        with suppress(OSError, subprocess.TimeoutExpired):
            subprocess.run([str(root/"System32"/"taskkill.exe"),"/F","/T","/PID",str(process.pid)],
                           check=False, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, timeout=3, creationflags=subprocess.CREATE_NO_WINDOW)
        if process.poll() is None:
            process.kill()
    else:
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
    process.wait(timeout=5)


def execute(job, settings, update):
    try:
        flags = {"creationflags":subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW} if os.name=="nt" else {
            "start_new_session":True}
        process = subprocess.Popen([sys.executable,"-m","fitvision.service.worker",str(job.folder)],
                                   stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **flags)
    except OSError:
        return Outcome("failed","worker_launch_failed")
    peak = 0
    used = {}
    state = None
    started = monotonic()
    try:
        worker = psutil.Process(process.pid)
        while process.poll() is None:
            if job.stop.is_set():
                state = Outcome("cancelled")
                break
            if monotonic()-started >= settings.timeout_s:
                state = Outcome("timed_out","execution_timeout")
                break
            with suppress(psutil.NoSuchProcess, psutil.AccessDenied):
                processes = [worker, *worker.children(recursive=True)]
                resident = 0
                for item in processes:
                    with suppress(psutil.NoSuchProcess, psutil.AccessDenied):
                        resident += item.memory_info().rss
                        times = item.cpu_times()
                        used[item.pid] = times.user + times.system
                peak = max(peak,resident)
                if resident > settings.worker_rss_bytes:
                    state = Outcome("failed","worker_memory_limit")
                    break
            progress=read_payload(job.folder/"progress.json")
            if progress:
                update(progress["frames"],progress["total"])
            job.stop.wait(.08)
        if state is None:
            saved = read_payload(job.folder/"outcome.json")
            if process.returncode == 0 and saved.get("status")=="succeeded":
                state = Outcome("succeeded",frames=saved["frames"])
            else:
                state = Outcome("failed",saved.get("reason","worker_exit"))
    finally:
        if process.poll() is None:
            kill_process(process)
    return Outcome(state.status,state.reason,state.frames,peak,sum(used.values()))


class JobPool:
    def __init__(self, settings, metrics, runner=execute):
        self.settings = settings
        self.metrics = metrics
        self.runner = runner
        self._condition = Condition()
        self._jobs = {}
        self._waiting = deque()
        self._running = 0
        self._closed = False
        self._threads = []
        self._storage = None

    def start(self):
        settings = self.settings
        settings.storage.mkdir(parents=True, exist_ok=True)
        # Single API process per service storage. Hard-crash directories age out on startup.
        old_cutoff = time()-max(86_400,settings.timeout_s+settings.ttl_s+settings.upload_timeout_s)
        for child in settings.storage.glob("fitvision-run-*"):
            with suppress(FileNotFoundError):
                if child.is_dir() and not child.is_symlink() and child.stat().st_mtime < old_cutoff:
                    shutil.rmtree(child,ignore_errors=True)
        self._storage = TemporaryDirectory(prefix="fitvision-run-",dir=settings.storage)
        for index in range(settings.workers):
            self._threads.append(Thread(target=self._work, name=f"fitvision-worker-{index}",daemon=True))
        self._threads.append(Thread(target=self._sweep,name="fitvision-sweep",daemon=True))
        for thread in self._threads:
            thread.start()

    def close(self):
        with self._condition:
            self._closed=True
            for job in self._jobs.values():
                job.stop.set()
            self._condition.notify_all()
        for thread in self._threads:
            thread.join(timeout=12)
        if self._storage is not None:
            self._storage.cleanup()

    @property
    def ready(self):
        return self._storage is not None and not self._closed

    def _expire_locked(self):
        cutoff=monotonic()-self.settings.ttl_s
        for identity,job in tuple(self._jobs.items()):
            if job.finished is not None and job.finished<=cutoff and not job.downloads:
                shutil.rmtree(job.folder,ignore_errors=True)
                del self._jobs[identity]

    def _sweep(self):
        with self._condition:
            while not self._closed:
                self._expire_locked()
                self._condition.wait(timeout=min(2.,self.settings.ttl_s/2))

    def reserve(self, request_id):
        with self._condition:
            self._expire_locked()
            active = self._running + len(self._waiting) + sum(j.status=="uploading" for j in self._jobs.values())
            if (not self.ready or active>=self.settings.workers+self.settings.waiting
                    or len(self._jobs)>=self.settings.retained):
                raise Busy
            identity = secrets.token_hex(16)
            folder = Path(self._storage.name)/identity
            folder.mkdir()
            job = Job(identity,folder,request_id)
            self._jobs[identity]=job
            return job

    def discard(self, job):
        with self._condition:
            if job.status=="uploading":
                shutil.rmtree(job.folder,ignore_errors=True)
                self._jobs.pop(job.id,None)

    def enqueue(self, job, config):
        with self._condition:
            if self._closed or job.status!="uploading":
                raise Busy
            (job.folder/"job.json").write_text(json.dumps(config),encoding="utf-8")
            job.status="queued"
            job.enqueued=monotonic()
            self._waiting.append(job)
            self._gauges()
            self._condition.notify_all()

    def _gauges(self):
        self.metrics.queue.set(len(self._waiting))
        self.metrics.running.set(self._running)

    def _finish(self, job, status, reason=None):
        for path in job.folder.iterdir():
            if path.name=="out" and status=="succeeded":
                continue
            if path.is_dir():
                shutil.rmtree(path,ignore_errors=True)
            else:
                with suppress(OSError):
                    path.unlink(missing_ok=True)
        job.finished=monotonic()
        job.status=status
        job.reason=reason
        self.metrics.jobs.labels(status).inc()
        event(log,"job_finished",job_id=job.id,request_id=job.request_id,status=status,reason=reason,
              frames=job.frames,attempts=job.attempts,**job.runtime)

    def _work(self):
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._closed or self._waiting)
                if self._closed:
                    return
                job = self._waiting.popleft()
                self._running+=1
                job.status="running"
                self._gauges()
            initial=monotonic()
            queue_seconds=initial-job.enqueued
            self.metrics.wait.observe(queue_seconds)
            event(log,"job_started",job_id=job.id,request_id=job.request_id)

            def update(frames,total):
                with self._condition:
                    job.frames=max(job.frames,frames)
                    job.total=total

            try:
                for attempt in range(self.settings.launch_retries+1):
                    with self._condition:
                        job.attempts=attempt+1
                    outcome=self.runner(job,self.settings,update)
                    if job.stop.is_set() or outcome.reason!="worker_launch_failed" or attempt>=self.settings.launch_retries:
                        break
                    self.metrics.retries.inc()
                if outcome.status=="succeeded" and not job.stop.is_set():
                    result=read_payload(job.folder/"out"/"report.json")
                    self.metrics.record(result,outcome)
            except Exception:
                outcome=Outcome("failed","worker_supervision_failed")
            spent=monotonic()-initial
            self.metrics.processing.observe(spent)
            with self._condition:
                self._running-=1
                job.runtime={"queue_seconds":queue_seconds,"worker_seconds":spent,
                             "peak_child_rss_bytes":outcome.peak_rss_bytes,"sampled_child_cpu_seconds":outcome.cpu_seconds}
                if job.stop.is_set():
                    self._finish(job,"cancelled")
                else:
                    job.frames=max(job.frames,outcome.frames)
                    self._finish(job,outcome.status,outcome.reason)
                self._gauges()
                self._condition.notify_all()

    def _find(self, identity):
        self._expire_locked()
        job=self._jobs.get(identity)
        if job is None or job.status=="uploading":
            raise KeyError(identity)
        return job

    def status(self, identity):
        with self._condition:
            return self._status(self._find(identity))

    def _status(self, job):
        return {"id":job.id,"state":job.status,"reason":job.reason,"request_id":job.request_id,
                "progress":{"frames":job.frames,"total":job.total},"created_at":job.created,
                "attempts":job.attempts,"execution":job.runtime.copy(),
                "artifacts":[name for name,filename in ARTIFACTS.items() if
                             job.status=="succeeded" and (job.folder/"out"/filename).is_file()]}

    def cancel(self, identity):
        with self._condition:
            job=self._find(identity)
            if job.status=="queued":
                self._waiting.remove(job)
                self._finish(job,"cancelled")
                self._gauges()
            elif job.status=="running":
                job.stop.set()
                job.status="cancelling"
            return self._status(job)

    def acquire(self, identity, artifact):
        with self._condition:
            job=self._find(identity)
            if job.status!="succeeded":
                raise Busy
            candidate=job.folder/"out"/ARTIFACTS[artifact]
            if not candidate.is_file():
                raise KeyError(artifact)
            job.downloads+=1
            return candidate

    def release(self, identity):
        with self._condition:
            job=self._jobs.get(identity)
            if job:
                job.downloads=max(0,job.downloads-1)
                self._expire_locked()

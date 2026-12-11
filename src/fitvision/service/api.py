"""Versioned workout jobs API with streamed, bounded uploads."""
from asyncio import timeout
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass
from hmac import compare_digest
import re
from time import perf_counter
from typing import Annotated, Literal
from uuid import uuid4

from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel
from starlette.requests import ClientDisconnect

from fitvision.workout import _matches_video_container

from .config import Settings
from .jobs import ARTIFACTS, Busy, JobPool, execute
from .observability import Metrics, event, log
from .registry import Registry

Extension = Literal["avi", "mp4", "webm", "mkv", "mov", "m4v"]
Exercise = Literal["squat", "bicep-curl", "shoulder-press", "auto"]
CountMode = Literal["fixed", "adaptive"]
Artifact = Literal["video", "report", "summary", "repetitions", "features", "tracks", "movement"]
BODY_SCHEMA = {"requestBody": {"required":True, "content":{"application/octet-stream":{
    "schema":{"type":"string","format":"binary"}}}}}
CONTENT_TYPE = {"video":"video/mp4", "report":"application/json"}


class JobProgress(BaseModel):
    frames: int
    total: int | None


class JobStatus(BaseModel):
    id: str
    state: Literal["queued","running","cancelling","succeeded","failed","cancelled","timed_out"]
    reason: str | None
    request_id: str
    progress: JobProgress
    created_at: float
    attempts: int
    execution: dict[str, int | float]
    artifacts: list[Artifact]


class LeasedFile(FileResponse):
    def __init__(self, *args, release, **kwargs):
        super().__init__(*args, **kwargs)
        self.release = release

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            self.release()


@dataclass(slots=True)
class Options:
    extension: Extension
    exercise: Exercise = "squat"
    counting: CountMode = "fixed"
    pose_model: str | None = None
    recognition_model: str | None = None
    equipment_model: str | None = None
    allow_experimental: bool = False
    coaching: bool = False
    estimated_3d: bool = False
    people: bool = False
    movement_details: bool = False
    detection_interval: Annotated[int, Query(ge=1,le=15)] = 1


def choose_models(registry, options):
    if options.exercise!="auto" and options.recognition_model:
        raise HTTPException(422,"A recognition model requires automatic exercise selection.")
    wanted = {"pose":options.pose_model or registry.default_pose.id}
    if options.exercise=="auto":
        if not options.recognition_model:
            raise HTTPException(422,"Automatic recognition requires a selected model.")
        wanted["recognition"]=options.recognition_model
    if options.equipment_model:
        wanted["equipment"]=options.equipment_model
    picked = {}
    for kind,identity in wanted.items():
        try:
            model=registry.choose(identity,kind,options.allow_experimental)
        except LookupError as exc:
            raise HTTPException(422,str(exc)) from exc
        except PermissionError as exc:
            raise HTTPException(403,str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(503,str(exc)) from exc
        picked[kind]={"id":model.id,"path":str(model.path.resolve()),"sha256":model.sha256,
                      "configuration":model.configuration}
    return picked


async def stream_upload(request, path, options, settings):
    raw_length = request.headers.get("content-length")
    if raw_length is not None:
        if not raw_length.isascii() or not raw_length.isdigit() or len(raw_length)>12:
            raise HTTPException(400,"Invalid Content-Length.")
        if int(raw_length)>settings.upload_bytes:
            raise HTTPException(413,"Video exceeds the configured upload limit.")
    header = bytearray()
    received = 0
    try:
        async with timeout(settings.upload_timeout_s):
            with path.open("xb") as binary:
                async for chunk in request.stream():
                    received += len(chunk)
                    if received>settings.upload_bytes:
                        raise HTTPException(413,"Video exceeds the configured upload limit.")
                    if len(header)<12:
                        header.extend(chunk[:12-len(header)])
                    binary.write(chunk)
    except TimeoutError as exc:
        raise HTTPException(408,"Video upload timed out.") from exc
    except ClientDisconnect as exc:
        raise HTTPException(400,"Video upload was interrupted.") from exc
    if raw_length is not None and received!=int(raw_length):
        raise HTTPException(400,"Uploaded byte count does not match Content-Length.")
    if received<12 or not _matches_video_container(header,options.extension):
        raise HTTPException(422,"Video header does not match its declared container.")


def create_app(settings=None, registry=None, runner=execute):
    settings=settings if settings is not None else Settings.from_env()
    registry=registry if registry is not None else Registry.load(settings.registry)
    metrics=Metrics()
    pool=JobPool(settings,metrics,runner)

    @asynccontextmanager
    async def lifespan(_app):
        pool.start()
        try:
            yield
        finally:
            pool.close()

    app=FastAPI(title="FitVision Analysis API",version="1.0.0",lifespan=lifespan,
                summary="Local workout video analysis and bounded background jobs")
    if settings.origins:
        app.add_middleware(CORSMiddleware,allow_origins=list(settings.origins),
                           allow_methods=["GET","POST","DELETE"],allow_headers=["Authorization","Content-Type","X-Request-ID"])

    @app.middleware("http")
    async def identify(request: Request, call_next):
        received=request.headers.get("x-request-id","")
        request.state.request_id=received if re.fullmatch(r"[A-Za-z0-9._-]{1,64}", received) else uuid4().hex
        started=perf_counter()
        response=await call_next(request)
        response.headers["X-Request-ID"]=request.state.request_id
        response.headers["Cache-Control"]="no-store"
        event(log,"http_request",request_id=request.state.request_id,method=request.method,
              route=getattr(request.scope.get("route"),"path","unmatched"),status=response.status_code,
              milliseconds=round((perf_counter()-started)*1000,3))
        return response

    def restricted(request: Request):
        if settings.token is not None:
            expected=f"Bearer {settings.token}".encode()
            auth=request.headers.get("authorization","").encode()
            if not compare_digest(auth,expected):
                raise HTTPException(401,"Authorization required.",headers={"WWW-Authenticate":"Bearer"})

    protected=[Depends(restricted)]

    @app.get("/healthz",tags=["operations"])
    def health():
        return {"status":"alive"}

    @app.get("/readyz",tags=["operations"],responses={503:{"description":"Required checkpoint or storage unavailable"}})
    def ready():
        running=pool.ready and registry.available(registry.default_pose)
        return JSONResponse({"status":"ready" if running else "unavailable"},status_code=200 if running else 503)

    @app.get("/metrics",tags=["operations"],dependencies=protected,include_in_schema=False)
    def measures():
        from prometheus_client import CONTENT_TYPE_LATEST

        return Response(metrics.render(),headers={"Content-Type":CONTENT_TYPE_LATEST})

    @app.get("/v1/models",tags=["metadata"],dependencies=protected)
    def models():
        return {"default_pose":registry.default_pose.id,
                "models":[model.public(registry.available(model)) for model in registry.models.values()]}

    @app.get("/v1/config",tags=["metadata"],dependencies=protected)
    def config():
        return {"max_upload_bytes":settings.upload_bytes,"max_artifact_bytes":settings.artifact_bytes,
                "max_frames":settings.max_frames,"max_pixels":settings.max_pixels,"max_duration_ms":settings.duration_ms,
                "workers":settings.workers,"waiting":settings.waiting,"retained_jobs":settings.retained,
                "job_timeout_seconds":settings.timeout_s,"retention_seconds":settings.ttl_s,
                "worker_rss_limit_bytes":settings.worker_rss_bytes}

    @app.post("/v1/jobs",status_code=202,tags=["jobs"],dependencies=protected,openapi_extra=BODY_SCHEMA,
              response_model=JobStatus,
              responses={413:{"description":"Video too large"},429:{"description":"Queue or retention full"},
                         503:{"description":"Model unavailable"}})
    async def submit(request: Request, options: Annotated[Options, Depends()]):
        """Upload a video body and receive an asynchronous job identifier."""
        mime=request.headers.get("content-type","").split(";",1)[0].strip().lower()
        if mime!="application/octet-stream" and not mime.startswith("video/"):
            raise HTTPException(415,"Send the binary video body with application/octet-stream or video/*.")
        models=choose_models(registry,options)
        try:
            job=pool.reserve(request.state.request_id)
        except Busy as exc:
            raise HTTPException(429,"Job capacity reached.",headers={"Retry-After":"2"}) from exc
        try:
            await stream_upload(request,job.folder/f"upload.{options.extension}",options,settings)
            pool.enqueue(job,{"analysis":asdict(options),"models":models,"cv_threads":settings.cv_threads,
                              "artifact_bytes":settings.artifact_bytes,
                              "limits":[settings.max_frames,settings.duration_ms,settings.max_pixels]})
        except Busy as exc:
            raise HTTPException(503,"Analysis service is shutting down.") from exc
        finally:
            pool.discard(job)
        return JSONResponse(pool.status(job.id),status_code=202,headers={"Location":f"/v1/jobs/{job.id}"})

    def missing():
        return HTTPException(404,"Job or artifact unavailable.")

    @app.get("/v1/jobs/{job_id}",tags=["jobs"],dependencies=protected,response_model=JobStatus)
    def status(job_id: str):
        try:
            return pool.status(job_id)
        except KeyError as exc:
            raise missing() from exc

    @app.delete("/v1/jobs/{job_id}",tags=["jobs"],dependencies=protected,response_model=JobStatus)
    def cancel(job_id: str):
        try:
            return pool.cancel(job_id)
        except KeyError as exc:
            raise missing() from exc

    @app.get("/v1/jobs/{job_id}/artifacts/{artifact}",tags=["artifacts"],dependencies=protected,
             responses={200:{"content":{"application/json":{},"text/csv":{},"video/mp4":{}}},
                        409:{"description":"Artifact unavailable until success"}})
    def download(job_id: str, artifact: Artifact):
        try:
            path=pool.acquire(job_id,artifact)
        except KeyError as exc:
            raise missing() from exc
        except Busy as exc:
            raise HTTPException(409,"Artifacts are only available for successful jobs.") from exc
        return LeasedFile(path,filename=ARTIFACTS[artifact],media_type=CONTENT_TYPE.get(artifact,"text/csv"),
                          release=lambda:pool.release(job_id))

    return app

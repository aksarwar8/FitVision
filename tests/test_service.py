"""API integration tests with real ASGI streaming and isolated job scheduling."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from time import monotonic, sleep
import json

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
pytest.importorskip("prometheus_client")

from fastapi.testclient import TestClient

from fitvision.service.api import create_app
from fitvision.service.config import Settings
from fitvision.service.jobs import Outcome, TERMINAL
from fitvision.service.registry import Model, Registry, sha256_file

AVI = b"RIFF\x00\x00\x00\x00AVI " + b"testing-payload"
TYPE = {"Content-Type":"application/octet-stream"}


def registered(tmp_path):
    weight = tmp_path/"fixture.task"
    weight.write_bytes(b"unit test checkpoint")
    default = Model("fixture-pose","pose","1","stable",weight,sha256_file(weight),
                    "https://example.org/model","test fixture",{},{"test":"unit"},{"v1":True})
    experimental=Model("alternate-pose","pose","2","experimental",weight,sha256_file(weight),
                       "https://example.org/model","test fixture",{},{"test":"unit"},{"v1":False})
    return Registry([default,experimental],default.id)


def success(job, settings, update):
    update(2, 3)
    result=job.folder/"out"
    result.mkdir()
    (result/"report.json").write_text(json.dumps({"processing":{"frames":3,"frames_with_pose":2,"processing_fps":15},
        "session":{"repetitions":1},"telemetry":{"landmark_slots":99,"visible_landmarks":52,
        "pose_initialization_ms":25},"predictions":[{"label":"unknown","confidence":.42,"is_window":True}]}),
        encoding="utf-8")
    (result/"annotated.mp4").write_bytes(b"example test artifact")
    (result/"summary.csv").write_text("reps\n1\n",encoding="utf-8")
    return Outcome("succeeded",frames=3)


def factory(tmp_path, runner=success, **kwargs):
    return TestClient(create_app(Settings(storage=tmp_path/"jobs",**kwargs),registered(tmp_path),runner))


def start(client, **kwargs):
    return client.post("/v1/jobs",params={"extension":"avi",**kwargs},content=AVI,headers=TYPE)


def finished(client, job, state=TERMINAL):
    deadline=monotonic()+7
    while monotonic()<deadline:
        response=client.get(f"/v1/jobs/{job}")
        if response.status_code==200 and response.json()["state"] in state:
            return response.json()
        sleep(.015)
    pytest.fail(f"Job did not reach {state}.")


def test_real_asgi_contract_metrics_download_and_forbidden_model(tmp_path):
    with factory(tmp_path) as client:
        assert client.get("/healthz").status_code==200
        assert client.get("/readyz").status_code==200
        spec=client.get("/openapi.json").json()
        assert spec["paths"]["/v1/jobs"]["post"]["requestBody"]["content"]["application/octet-stream"]
        assert client.get("/v1/models").json()["default_pose"]=="fixture-pose"
        assert start(client,pose_model="alternate-pose").status_code==403
        created=start(client,pose_model="alternate-pose",allow_experimental=True)
        assert created.status_code==202
        assert created.headers["x-request-id"]==created.json()["request_id"]
        identity=created.json()["id"]
        result=finished(client,identity)
        assert result["state"]=="succeeded"
        assert result["progress"]=={"frames":3,"total":3}
        url=created.headers["location"]+"/artifacts/"
        assert client.get(url+"report").json()["session"]["repetitions"]==1
        byte_range=client.get(url+"video",headers={"Range":"bytes=0-2"})
        assert byte_range.status_code==206 and byte_range.content==b"exa"
        assert client.get(url+"unknown").status_code==422
        assert client.get(url+"tracks").status_code==404
        assert client.get("/v1/jobs/not-a-job").status_code==404
        measures=client.get("/metrics").text
        assert 'fitvision_jobs_total{state="succeeded"} 1.0' in measures
        assert 'fitvision_landmarks_total{coverage="missing"} 47.0' in measures
        assert 'fitvision_recognition_predictions_total{decision="abstained"} 1.0' in measures
    assert not list((tmp_path/"jobs").iterdir())


def test_invalid_upload_cleanup_cors_and_token(tmp_path):
    token="token-for-local-integration-tests"
    with factory(tmp_path,upload_bytes=40,origins=("http://localhost:3000",),token=token) as client:
        authorized={**TYPE,"Authorization":"Bearer "+token}
        assert start(client).status_code==401
        assert client.post("/v1/jobs?extension=avi",headers=authorized,content=b"unknown"*2).status_code==422
        assert client.post("/v1/jobs?extension=avi",headers=authorized,content=b"A"*41).status_code==413
        def excessive():
            yield AVI
            yield b"x"*30
        assert client.post("/v1/jobs?extension=avi",headers=authorized,content=excessive()).status_code==413
        response=client.post("/v1/jobs?extension=avi",headers={"Authorization":"Bearer "+token},content=AVI)
        assert response.status_code==415
        assert client.post("/v1/jobs?extension=../avi",headers=authorized,content=AVI).status_code==422
        headers={"Origin":"http://localhost:3000","Access-Control-Request-Method":"POST"}
        assert client.options("/v1/jobs",headers=headers).headers["access-control-allow-origin"]=="http://localhost:3000"
        assert "access-control-allow-origin" not in client.options("/v1/jobs",headers={**headers,"Origin":"http://elsewhere"}).headers
        assert not list((tmp_path/"jobs").glob("*/*"))


def test_queue_capacity_cancel_and_concurrent_requests(tmp_path):
    admitted=Event()
    def wait_for_cancel(job, _settings, update):
        update(1,4)
        admitted.set()
        job.stop.wait(7)
        return Outcome("cancelled")
    with factory(tmp_path,wait_for_cancel,waiting=1) as client, ThreadPoolExecutor(3) as clients:
        first=start(client).json()["id"]
        assert admitted.wait(3)
        responses=list(clients.map(lambda _:start(client),range(3)))
        assert sorted(r.status_code for r in responses)==[202,429,429]
        second=next(r.json()["id"] for r in responses if r.status_code==202)
        assert client.get(f"/v1/jobs/{second}/artifacts/video").status_code==409
        assert client.delete(f"/v1/jobs/{second}").json()["state"]=="cancelled"
        assert client.delete(f"/v1/jobs/{first}").json()["state"] in ("cancelling","cancelled")
        assert finished(client,first)["state"]=="cancelled"
        assert not list((tmp_path/"jobs").glob("*/*/upload.*"))


def test_missing_checkpoint_launch_retry_and_inference_error(tmp_path):
    attempts=[]
    def fails(job, _settings, _update):
        attempts.append(job.id)
        if len(attempts)==1:
            return Outcome("failed","worker_launch_failed")
        return Outcome("failed","inference_failed")
    with factory(tmp_path,fails) as client:
        created=start(client).json()
        status=finished(client,created["id"])
        assert status["reason"]=="inference_failed" and status["attempts"]==2
        (tmp_path/"fixture.task").unlink()
        assert client.get("/readyz").status_code==503
        assert start(client).status_code==503


def test_real_worker_timeout_and_ttl_cleanup(tmp_path):
    from fitvision.service.jobs import execute

    with factory(tmp_path,execute,timeout_s=.01,ttl_s=.8) as client:
        identity=start(client).json()["id"]
        assert finished(client,identity)["reason"]=="execution_timeout"
        cutoff=monotonic()+4
        while monotonic()<cutoff:
            if client.get(f"/v1/jobs/{identity}").status_code==404:
                break
            sleep(.05)
        else:
            pytest.fail("Expired job remains accessible.")
        assert not list((tmp_path/"jobs").glob("*/*"))


def test_registry_promotion_requires_passes(tmp_path):
    path=tmp_path/"model.task"
    path.touch()
    with pytest.raises(ValueError,match="Stable"):
        Model("unproven","pose","1","stable",path,sha256_file(path),"https://example.org/model",
              "test",{},{"test":"unit"},{"external_f1":False})


def test_real_video_end_to_end_when_model_available(tmp_path):
    import cv2
    import numpy as np
    from fitvision.service.registry import shipped_models

    pose=shipped_models()[0]
    if not pose.path.is_file():
        pytest.skip("Download the pinned public MediaPipe model to run the real worker integration.")
    video=tmp_path/"small.avi"
    writer=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*"MJPG"),10,(64,64))
    assert writer.isOpened()
    for frame in range(5):
        writer.write(np.full((64,64,3),38+frame,np.uint8))
    writer.release()
    with TestClient(create_app(Settings(storage=tmp_path/"jobs",timeout_s=30),Registry(shipped_models()))) as client:
        response=client.post("/v1/jobs?extension=avi&coaching=true",content=video.read_bytes(),headers=TYPE)
        assert response.status_code==202
        job=response.json()["id"]
        # Real CI downloads and initializes a pinned CPU MediaPipe task.
        end=monotonic()+25
        while monotonic()<end:
            status=client.get(f"/v1/jobs/{job}").json()
            if status["state"] in TERMINAL:
                break
            sleep(.05)
        assert status["state"]=="succeeded",status
        report=client.get(f"/v1/jobs/{job}/artifacts/report").json()
        assert report["processing"]["frames"]==5
        assert report["session"]["repetitions"]==0 and "movement_analysis" in report
        invalid=client.post("/v1/jobs?extension=avi",content=AVI,headers=TYPE)
        assert invalid.status_code==202
        assert finished(client,invalid.json()["id"])["reason"]=="video_or_analysis_invalid"

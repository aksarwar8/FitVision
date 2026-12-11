"""Measure standalone and loopback API workloads on identical local footage."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, suppress
from hashlib import sha256
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
from threading import Event, Thread
from time import perf_counter, sleep

import cv2
import httpx
import numpy as np
import psutil

from fitvision.equipment.sources import file_digest, write_json
from fitvision.workout import analyze_video


class Resources:
    def __init__(self, pid):
        self.process = psutil.Process(pid)
        self.samples = []
        self.cpu_by_pid = {}
        self.stop = Event()
        self.thread = Thread(target=self.poll,daemon=True)

    def poll(self):
        while not self.stop.is_set():
            try:
                peers=[self.process,*self.process.children(recursive=True)]
                rss=0
                for child in peers:
                    with suppress(psutil.NoSuchProcess,psutil.AccessDenied):
                        rss+=child.memory_info().rss
                        times=child.cpu_times()
                        self.cpu_by_pid[child.pid]=times.user+times.system
                self.samples.append(rss)
            except (psutil.NoSuchProcess,psutil.AccessDenied):
                return
            self.stop.wait(.04)

    def __enter__(self):
        times=self.process.cpu_times()
        self.initial_cpu=times.user+times.system
        self.initial_rss=self.process.memory_info().rss
        self.thread.start()
        return self

    def __exit__(self,*_):
        self.stop.set()
        self.thread.join()

    def report(self):
        return {"peak_tree_rss_mib": max(self.samples,default=self.initial_rss)/1024**2,
                "initial_scope_rss_mib":self.initial_rss/1024**2,"scope_cpu_seconds":max(0.,sum(self.cpu_by_pid.values())-self.initial_cpu)}


@contextmanager
def serve(pose, workers, run, output):
    with socket.socket() as port:
        port.bind(("127.0.0.1",0))
        selected=port.getsockname()[1]
    environment={**os.environ,"FITVISION_API_WORKERS":str(workers),"FITVISION_POSE_MODEL":str(pose.resolve()),
                 "FITVISION_API_STORAGE":str((output/"spool").resolve()),"FITVISION_API_TOKEN":""}
    log=output/f"{run}.log"
    with log.open("w",encoding="utf-8") as writer:
        process=subprocess.Popen([sys.executable,"-m","fitvision.service","--port",str(selected)],
                                 env=environment,stdout=writer,stderr=subprocess.STDOUT)
        url=f"http://127.0.0.1:{selected}"
        started=perf_counter()
        try:
            while perf_counter()-started<30:
                if process.poll() is not None:
                    raise RuntimeError(f"Backend exited. Inspect {log}.")
                try:
                    if httpx.get(url+"/readyz",timeout=.3).status_code==200:
                        break
                except httpx.TransportError:
                    pass
                sleep(.1)
            else:
                raise RuntimeError(f"Backend did not become ready. Inspect {log}.")
            yield process,url,perf_counter()-started
        finally:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def digest(data):
    return sha256(data).hexdigest()


def benchmark_report(report,duration,video,csv):
    return {"wall_seconds":duration,"frames":report["processing"]["frames"],
            "frame_loop_fps":report["processing"]["processing_fps"],
            "pose_p95_ms":report["telemetry"]["pose_p95_ms"],
            "pose_initialization_ms":report["telemetry"]["pose_initialization_ms"],
            "rep_count":report["session"]["repetitions"],
            "session":report["session"],"reps":report["repetitions"],
            "annotated_sha256":digest(video),"csv_sha256":{name:digest(data) for name,data in csv.items()}}


def standalone(payload, extension, pose):
    started=perf_counter()
    telemetry={}
    analysis=analyze_video(payload,extension,"squat","fixed",pose,telemetry=telemetry)
    report=json.loads(analysis.report_json)
    report["telemetry"]=telemetry
    csv={name:getattr(analysis,name+"_csv") for name in ("features","repetitions","summary")}
    return benchmark_report(report,perf_counter()-started,analysis.video,csv)


def remote(payload, extension, url):
    started=perf_counter()
    with httpx.Client(base_url=url,timeout=30) as client:
        submitted=client.post("/v1/jobs",params={"extension":extension},
                              headers={"Content-Type":"application/octet-stream"},content=payload)
        submitted.raise_for_status()
        path=submitted.headers["location"]
        while perf_counter()-started < 210:
            status=client.get(path)
            status.raise_for_status()
            job=status.json()
            if job["state"]=="succeeded":
                break
            if job["state"] in ("failed","cancelled","timed_out"):
                raise RuntimeError(job["reason"] or job["state"])
            sleep(.075)
        else:
            raise TimeoutError("Benchmark did not receive a terminal job.")
        artifacts=path+"/artifacts/"
        files={}
        for name in ("report","video","features","repetitions","summary"):
            response=client.get(artifacts+name)
            response.raise_for_status()
            files[name]=response.content
        result=benchmark_report(json.loads(files["report"]),perf_counter()-started,files["video"],
                                {name:files[name] for name in ("features","repetitions","summary")})
        return {**result,**job["execution"]}


def measure(operation,count,batch,pid):
    rows,failures=[],[]
    with Resources(pid) as resource, ThreadPoolExecutor(max_workers=batch) as executor:
        started=perf_counter()
        for offset in range(0,count,batch):
            futures=[executor.submit(operation) for _ in range(min(batch,count-offset))]
            for future in futures:
                try:
                    rows.append(future.result())
                except Exception as error:
                    failures.append(type(error).__name__+": "+str(error))
        elapsed=perf_counter()-started
    latency=[job["wall_seconds"] for job in rows]
    return {"submitted":count,"successful":len(rows),"failures":failures,"failure_rate":len(failures)/count,
            "concurrent_clients":batch,"wall_seconds":elapsed,"jobs_per_minute":60*len(rows)/elapsed,
            "aggregate_end_to_end_fps":sum(r["frames"] for r in rows)/elapsed,
            "request_p50_ms":float(np.percentile(latency,50)*1000) if latency else None,
            "request_p95_ms":float(np.percentile(latency,95)*1000) if latency else None,
            **resource.report(),"jobs":rows}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--pose",type=Path,default=Path("models/pose_landmarker_lite.task"))
    parser.add_argument("--count",type=int,default=4)
    args=parser.parse_args()
    cv2.setNumThreads(2)
    args.output.mkdir(parents=True,exist_ok=False)
    payload=args.video.read_bytes()
    extension=args.video.suffix.lstrip(".").lower()
    results={}
    fn=lambda:standalone(payload,extension,args.pose)
    for name,batch in (("standalone_serial",1),("standalone_concurrent",2)):
        results[name]=measure(fn,args.count,batch,os.getpid())
    for name,batch,workers in (("api_serial",1,1),("api_concurrent_queued",2,1),("api_concurrent_workers",2,2)):
        with serve(args.pose,workers,name,args.output) as (child,url,startup):
            results[name]=measure(lambda:remote(payload,extension,url),args.count,batch,child.pid)
            results[name].update({"worker_limit":workers,"api_startup_seconds":startup})
    comparison=[]
    for comparison_name,result in results.items():
        comparison.extend((comparison_name,job) for job in result["jobs"])
    reference=comparison[0][1]
    parity={key:all(job[key]==reference[key] for _,job in comparison) for key in (
        "session","reps","csv_sha256","annotated_sha256")}
    write_json(args.output/"report.json",{"video_sha256":file_digest(args.video),"model_sha256":file_digest(args.pose),
                                         "platform":sys.platform,"count_per_arm":args.count,
                                         "comparison":results,"all_outputs_match":parity})


if __name__=="__main__":
    main()

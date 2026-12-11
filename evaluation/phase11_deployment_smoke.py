"""Smoke a running CPU Compose stack using one locally licensed workout clip."""
import argparse
from os import getenv
from pathlib import Path
from time import monotonic, sleep

import httpx

from fitvision.equipment.sources import file_digest, write_json


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    base="http://127.0.0.1:8000"
    streamlit="http://127.0.0.1:8501/_stcore/health"
    prometheus="http://127.0.0.1:9090"
    grafana="http://127.0.0.1:3000"
    token=getenv("FITVISION_API_TOKEN")
    checks={}
    with httpx.Client(timeout=15,trust_env=False) as client:
        for name,url in (("api_readiness",base+"/readyz"),("streamlit_health",streamlit),
                         ("prometheus_readiness",prometheus+"/-/ready"),("grafana_health",grafana+"/api/health")):
            response=client.get(url)
            response.raise_for_status()
            checks[name]=response.status_code
        auth={"Authorization":f"Bearer {token}"} if token else {}
        submit=client.post(base+"/v1/jobs",params={"extension":args.video.suffix.lstrip(".").lower(),"coaching":True},
                           headers={**auth,"Content-Type":"application/octet-stream"},content=args.video.read_bytes())
        submit.raise_for_status()
        url=base+submit.headers["Location"]
        stop=monotonic()+75
        while monotonic()<stop:
            status=client.get(url,headers=auth)
            status.raise_for_status()
            result=status.json()
            if result["state"] not in {"queued","running","cancelling"}:
                break
            sleep(.2)
        if result["state"]!="succeeded":
            raise RuntimeError(f"Container analysis did not succeed: {result['state']} {result['reason']}")
        report=client.get(url+"/artifacts/report",headers=auth).raise_for_status().json()
        media=client.get(url+"/artifacts/video",headers={**auth,"Range":"bytes=0-31"})
        measures=client.get(base+"/metrics",headers=auth).raise_for_status().text
        search=client.get(grafana+"/api/search",params={"query":"FitVision operations"}).raise_for_status().json()
        if media.status_code!=206 or not any(item["uid"]=="fitvision-operations" for item in search) or (
            'fitvision_jobs_total{state="succeeded"}' not in measures
        ):
            raise RuntimeError("Range download, metrics or dashboard verification failed.")
        found=False
        stop=monotonic()+22
        while monotonic()<stop:
            series=client.get(prometheus+"/api/v1/query",
                              params={"query":'fitvision_jobs_total{state="succeeded"}'}).raise_for_status().json()
            if series["data"]["result"]:
                found=True
                break
            sleep(.6)
        if not found:
            raise RuntimeError("Prometheus did not scrape the successful job.")
    write_json(args.output,{"health":checks,"os":"Linux x86_64 containers on Docker Desktop",
                            "processor":"CPU","frames":report["processing"]["frames"],
                            "repetitions":report["session"]["repetitions"],"partial_download_http":media.status_code,
                            "prometheus_scrape":found,"grafana_dashboard":"fitvision-operations",
                            "video_sha256":file_digest(args.video),"movement_report":"movement_analysis" in report})


if __name__=="__main__":
    main()

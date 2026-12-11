"""Person proposal and recovery comparisons on the historical DVIDS diagnostic."""

import argparse
from dataclasses import replace
from pathlib import Path
from time import perf_counter, perf_counter_ns

import cv2
import numpy as np
import psutil

from evaluation.phase8_people import reclassify_fixture
from evaluation.tracking import score
from fitvision.equipment import Box, Detection
from fitvision.equipment.sources import file_digest, read_json, write_json
from fitvision.multi_pose import MediaPipeMultiPoseEstimator, person_geometry
from fitvision.pose import PoseConfig
from fitvision.research.detection import nms
from fitvision.research.landmarks import Region
from fitvision.tracking import EquipmentTracker, TrackConfig
from fitvision.video import OpenCVSource


def crop_candidates(frame, estimator, old, seen, *, min_score=.55):
    h,w=frame.bgr.shape[:2]
    regions=[]
    # Recovery proposals grow around lost or currently weak tracks.
    for track in old:
        if track.state=="lost" or not any(det.box.iou(track.point.box)>.35 for det in seen):
            a,b,c,d=track.point.box.xyxy
            padding=.38*max(c-a,d-b)
            regions.append(Region(max(0,int(a-padding)),max(0,int(b-padding)),min(w,int(c+padding)),min(h,int(d+padding))))
    # An image with fewer confirmed people may still contain a background subject.
    if len(seen)<2:
        regions.extend((Region(0,0,int(.62*w),h),Region(int(.38*w),0,w,h)))
    candidates=[]
    for r in set(regions):
        if min(r.x2-r.x1,r.y2-r.y1)<48:
            continue
        crop=replace(frame,bgr=frame.bgr[r.y1:r.y2,r.x1:r.x2].copy())
        for p in estimator.estimate_people(crop)[0]:
            estimated=person_geometry(r.remap(p,w,h),w,h)
            if estimated is not None:
                box,confidence=estimated
                if confidence>=min_score and all(box.iou(det.box)<.55 for det in seen):
                    candidates.append(Detection(box,0,confidence*.92))
    return candidates


def collect(ref,pose_path,method):
    path=Path(ref["path"])
    if file_digest(path)!=ref["sha256"]:
        raise ValueError("Historical person reference video changed.")
    truth={row["index"]:row["boxes"] for row in ref["frames"]}
    elapsed=[]
    observations=[]
    process=psutil.Process()
    base=peak=process.memory_info().rss
    tracker=EquipmentTracker(TrackConfig(mode="kalman",high_score=.50,low_score=.25))
    tracks=()
    hog=None
    if method=="hog":
        hog=cv2.HOGDescriptor()
        hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
    with MediaPipeMultiPoseEstimator(PoseConfig(pose_path)) as estimator, OpenCVSource(path) as source:
        start=perf_counter()
        for frame in source.frames():
            tick=perf_counter_ns()
            h,w=frame.bgr.shape[:2]
            if method=="hog":
                boxes,weights=hog.detectMultiScale(frame.bgr,winStride=(8,8),scale=1.08)
                detected=[Detection(Box(x,y,x+bw,y+bh),0,float(1/(1+np.exp(-weight)))) for (x,y,bw,bh),weight in zip(boxes,weights)]
            else:
                poses=estimator.estimate_people(frame)[0]
                detected=[Detection(box,0,conf) for p in poses
                          if (result:=person_geometry(p,w,h)) is not None for box,conf in (result,)]
                if method=="crop-recovery":
                    detected=nms((*detected,*crop_candidates(frame,estimator,tracks,detected)),.50)
            if method=="crop-recovery":
                tracks=tracker.update(frame.timestamp_ms,tuple(detected))
            scaled=None
            if frame.index in truth:
                sx,sy=w/ref["annotation_width"],h/ref["annotation_height"]
                scaled=[(i,0,Box(a*sx,b*sy,c*sx,d*sy)) for i,a,b,c,d in truth[frame.index]]
            observations.append((frame.timestamp_ms,scaled,tuple(detected)))
            elapsed.append((perf_counter_ns()-tick)/1e6)
            peak=max(peak,process.memory_info().rss)
        seconds=perf_counter()-start
    return observations,{"frames":len(elapsed),"fps":len(elapsed)/seconds,"p50_ms":float(np.median(elapsed)),
                         "p95_ms":float(np.percentile(elapsed,95)),"peak_rss_mib":peak/1024**2,
                         "rss_increase_mib":(peak-base)/1024**2}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--pose",type=Path,default=Path("models/pose_landmarker_lite.task"))
    args=parser.parse_args()
    cv2.setNumThreads(2)
    ref=read_json(args.reference)
    trackers={"greedy":TrackConfig(mode="greedy",high_score=.50,low_score=.25),
              "kalman":TrackConfig(mode="kalman",high_score=.50,low_score=.25),
              "long-gap":TrackConfig(mode="kalman",high_score=.50,low_score=.25,max_gap_ms=1250),
              "two-pass":TrackConfig(mode="byte",high_score=.50,low_score=.25)}
    real={}
    for method in ("mediapipe","crop-recovery","hog"):
        obs,timing=collect(ref,args.pose,method)
        real[method]={"timing":timing,"tracking":{name:score(obs,cfg) for name,cfg in trackers.items()}}
    fixture=list(reclassify_fixture())
    write_json(args.output,{"evidence":"historical sparse DVIDS labels","reference_sha256":file_digest(args.reference),
                            "media_sha256":ref["sha256"],"real":real,
                            "synthetic_crossing":{name:score(fixture,cfg) for name,cfg in trackers.items()}})


if __name__=="__main__":
    main()

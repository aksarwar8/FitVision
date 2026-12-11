"""Window, change, HMM and duration comparisons on fresh and historical clips."""

import argparse
from dataclasses import replace
from pathlib import Path
from statistics import mean

import cv2
import numpy as np
from scipy.optimize import minimize_scalar

from evaluation.phase8_metrics import internal_boundaries, segment_metrics
from evaluation.phase9_recognition import macro
from fitvision.equipment.sources import file_digest, read_json, write_json
from fitvision.features import FeatureExtractor
from fitvision.pose import MediaPipePoseEstimator, PoseConfig
from fitvision.recognition.models import load_predictor
from fitvision.recognition.sequence import CausalWindows, frame_vector
from fitvision.research.temporal import SEGMENT_LABELS, calibrated, segment_probabilities
from fitvision.video import OpenCVSource
from fitvision.workout_segments import Interval, Stillness, Timeline


def observations(path,pose_path,model):
    extractor,windows,rest=FeatureExtractor(),CausalWindows(model.spec),Stillness()
    times,p,quiet,coverage=[],[],[],[]
    with MediaPipePoseEstimator(PoseConfig(pose_path)) as estimator, OpenCVSource(path) as source:
        for frame in source.frames():
            h,w=frame.bgr.shape[:2]
            if w>640:
                frame=replace(frame,bgr=cv2.resize(frame.bgr,(640,round(640*h/w)),interpolation=cv2.INTER_AREA))
                h,w=frame.bgr.shape[:2]
            pose=estimator.estimate(frame)
            features=extractor.extract(frame.index,frame.timestamp_ms,pose.landmarks,w,h)
            stationary=rest.update(features)
            for window in windows.push(frame.timestamp_ms,frame_vector(features,pose.landmarks,w,h)):
                times.append(window.end_ms)
                p.append(model.probabilities(window.values[None])[0])
                quiet.append(stationary)
                coverage.append(float(np.isfinite(window.values).mean()))
        duration=frame.timestamp_ms+(int(np.median(np.diff(times)))//model.spec.hop if len(times)>1 else 100)
    return times,np.asarray(p),quiet,coverage,duration


def score_case(path, pose, model, references, temperature, threshold):
    times,p,quiet,coverage,duration=observations(path,pose,model)
    if not times:
        raise ValueError(f"No complete windows for {path}")
    if references is None:
        raise ValueError("Reference intervals are required.")
    valid=np.asarray(coverage)>=model.min_coverage
    p=np.where(valid[:,None],p,.25)
    scores={}
    for method in ("frozen-baseline","raw","smooth","change","hmm","duration"):
        predictions=segment_probabilities(p,quiet,temperature=1. if method=="frozen-baseline" else temperature,
                                          threshold=model.confidence if method=="frozen-baseline" else threshold,
                                          margin=0. if method=="frozen-baseline" else .12,
                                          mode="raw" if method=="frozen-baseline" else method)
        timeline=Timeline(max_gap_ms=800)
        if times[0]>0:
            timeline.update(0,"unknown")
        for t,label,good in zip(times,predictions,valid,strict=True):
            timeline.update(t,label if good else "unknown")
        predicted=timeline.result(max(times[-1],duration))
        unsupported=[predictions[i] if valid[i] else "unknown" for i,t in enumerate(times) if any(
            row.label=="unknown" and row.start_ms<=t<row.end_ms for row in references)]
        out={**segment_metrics(references,predicted),"internal":internal_boundaries(references,predicted),
             "unsupported_windows":len(unsupported),"unsupported_accepted":sum(p in SEGMENT_LABELS[:3] for p in unsupported),
             "scored_intervals":[[r.start_ms,r.end_ms,r.label] for r in predicted]}
        scores[method]=out
    return scores


def stitch(rows,output):
    writer=cv2.VideoWriter(str(output),cv2.VideoWriter_fourcc(*"MJPG"),10.,(640,360))
    if not writer.isOpened():
        raise OSError("Could not open synthetic montage video.")
    start=0
    intervals=[]
    order=("squat-side","ammo-rest","navy-pushups","press-active","air-pushups","trx-active")
    try:
        for name in order:
            item=next(r for r in rows if r["id"]==name)
            label="unknown" if item.get("unsupported") else "rest" if item["label"]=="idle-other" else item["label"]
            end=start
            with OpenCVSource(Path(item["video"])) as source:
                for frame in source.frames():
                    h,w=frame.bgr.shape[:2]
                    ratio=min(640/w,360/h)
                    W,H=round(w*ratio),round(h*ratio)
                    img=np.zeros((360,640,3),np.uint8)
                    a,b=(360-H)//2,(640-W)//2
                    img[a:a+H,b:b+W]=cv2.resize(frame.bgr,(W,H),interpolation=cv2.INTER_AREA)
                    writer.write(img)
                    end+=100
            intervals.append(Interval(start,end,label,1.))
            start=end
    finally:
        writer.release()
    return intervals


def summarize(cases):
    summary={}
    for method in next(iter(cases.values())):
        values=[r[method] for r in cases.values()]
        total,estimated,matched=(sum(r[k] for r in values) for k in ("reference_segments","predicted_segments","matches"))
        bounds=sum(r["boundary_samples"] for r in values)
        unsupported=sum(r["unsupported_windows"] for r in values)
        names=set().union(*(r["time_iou_by_label"] for r in values))
        summary[method]={"segment_precision":matched/max(1,estimated),"segment_recall":matched/max(1,total),
                         "segment_f1":2*matched/max(1,estimated+total),"matched_segments":matched,"reference_segments":total,
                         "boundary_mae_ms":sum((r["boundary_mae_ms"] or 0)*r["boundary_samples"] for r in values)/bounds if bounds else None,
                         "false_accepted_unsupported_fraction":sum(r["unsupported_accepted"] for r in values)/unsupported if unsupported else None,
                         "unsupported_windows":unsupported,
                         "mean_clip_temporal_iou_by_label":{label:mean(r["time_iou_by_label"][label] for r in values
                                                                      if label in r["time_iou_by_label"]) for label in sorted(names)}}
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("independent",type=Path,help="The verified extracted media inventory.")
    parser.add_argument("output",type=Path)
    parser.add_argument("--pose",type=Path,default=Path("models/pose_landmarker_lite.task"))
    parser.add_argument("--checkpoint",type=Path,default=Path("artifacts/phase4/models/logistic.pt"))
    parser.add_argument("--development",type=Path,default=Path("artifacts/phase4/mmfit-windows.npz"))
    parser.add_argument("--historical",type=Path,default=Path("evaluation/results/phase8_reviewed_cohort.json"))
    args=parser.parse_args()
    cv2.setNumThreads(2)
    model=load_predictor(args.checkpoint)
    with np.load(args.development,allow_pickle=False) as dev:
        val=dev["split"]=="val"
        p,y=model.probabilities(dev["values"][val]),dev["y"][val]
    temperature=float(minimize_scalar(lambda t:-np.log(calibrated(p,t)[np.arange(len(y)),y]).mean(),
                                     bounds=(.3,4.),method="bounded").x)
    calibrated_val=calibrated(p,temperature)
    threshold=max((.4,.5,.6,.7,.8,.9),key=lambda t:(macro(y,np.where(calibrated_val.max(1)>=t,calibrated_val.argmax(1),4)),-t))
    rows=read_json(args.independent)
    fresh={}
    for row in rows:
        path=Path(row["video"])
        if file_digest(path)!=row["sha256"]:
            raise ValueError(f"Reviewed video changed: {path}")
        label="unknown" if row.get("unsupported") else "rest" if row["label"]=="idle-other" else row["label"]
        duration=round((row["source_end_s"]-row["source_start_s"])*1000)
        fresh[row["id"]]=score_case(path,args.pose,model,[Interval(0,duration,label,1.)],temperature,threshold)
    historic=next(row for row in read_json(args.historical)["clips"] if row["id"]=="natural-w13")
    historic_path=Path(historic["path"])
    if file_digest(historic_path)!=historic["sha256"]:
        raise ValueError("Historical video has changed.")
    test_history=score_case(historic_path,args.pose,model,[Interval(a,b,c,1.) for a,b,c in historic["segments"]],
                            temperature,threshold)
    montage=args.output.with_suffix(".avi")
    if montage.exists():
        raise FileExistsError(montage)
    montage_ref=stitch(rows,montage)
    synthetic=score_case(montage,args.pose,model,montage_ref,temperature,threshold)
    write_json(args.output,{"checkpoint_sha256":file_digest(args.checkpoint),"temperature":temperature,
                            "validation_threshold":threshold,"fresh_source_groups":len({r["source_id"] for r in rows}),
                            "fresh_single_clip_results":fresh,"fresh_summary":summarize(fresh),
                            "historical_natural_workout":summarize({"w13":test_history}),
                            "synthetic_hard_cuts":summarize({"montage":synthetic}),
                            "montage_boundaries":[[r.start_ms,r.end_ms,r.label] for r in montage_ref]})


if __name__=="__main__":
    main()

"""Paired pose filters and synthetic robustness on reviewed Phase 8 footage."""

import argparse
import csv
from dataclasses import replace
from pathlib import Path
from statistics import mean
from time import perf_counter_ns

import cv2
import numpy as np
from sklearn.metrics import f1_score

from evaluation.phase8_metrics import frame_metrics, internal_boundaries
from fitvision.coaching import MovementCoach
from fitvision.equipment.sources import file_digest, read_json, write_json
from fitvision.exercises import PROFILES
from fitvision.features import FeatureExtractor
from fitvision.geometry import joint_angle
from fitvision.movement_geometry import point_confidence
from fitvision.movement_phases import PHASES, velocity_baseline
from fitvision.multi_pose import MediaPipeMultiPoseEstimator
from fitvision.pose import MediaPipePoseEstimator, PoseConfig, PoseResult
from fitvision.recognition.sequence import CLASSES, CausalWindows, frame_vector
from fitvision.repetitions import RepCounter
from fitvision.research.corruptions import Corruption, conditions
from fitvision.research.landmarks import AdaptiveCrop, LandmarkFilter, offline_landmarks
from fitvision.research.statistics import paired_bootstrap, pareto, selective_curve
from fitvision.research.temporal import adaptive_phases, phase_hmm, template_dtw
from fitvision.research.viewpoints import VIEWS, ViewSmoother, classify, evidence
from fitvision.video import OpenCVSource
from fitvision.workout_segments import Interval, Timeline


def collect(case, pose_path, corruption, *, stride=2, roi=None):
    source_path = Path(case["path"])
    if file_digest(source_path) != case["sha256"]:
        raise ValueError(f"Reference source changed: {source_path}")
    points, times, native_ids, ms, maps = [], [], [], [], []
    with (OpenCVSource(source_path) as source,
          (MediaPipePoseEstimator(PoseConfig(pose_path), include_world=True) if roi is None
           else MediaPipeMultiPoseEstimator(PoseConfig(pose_path), 1, include_world=True)) as estimator):
        if roi is not None:
            def image_pose(f):
                poses, elapsed = estimator.estimate_people(f)
                return poses[0] if poses else PoseResult((), elapsed)
            adapter = AdaptiveCrop(image_pose) if roi else None
        for frame in source.frames():
            if case.get("stop_ms") is not None and frame.timestamp_ms > case["stop_ms"]:
                break
            if frame.index % stride and not (case.get("angle_reference") and frame.index in (20,65,185)):
                continue
            image, transform = corruption.apply(frame.bgr)
            h, w = image.shape[:2]
            tick = perf_counter_ns()
            converted = replace(frame, bgr=image)
            row = estimator.estimate(converted) if roi is None else (
                adapter.estimate(converted) if roi else image_pose(converted))
            ms.append((perf_counter_ns()-tick)/1e6)
            native_ids.append(frame.index)
            times.append(frame.timestamp_ms)
            points.append(row)
            maps.append(transform)
    details = {"crops": adapter.crops, "fallbacks": adapter.fallbacks} if roi else {}
    return w, h, times, native_ids, points, ms, maps, details


def ml_array(poses, width, height, matrices):
    output = np.full((len(poses),33,2), np.nan)
    for i,(pose, matrix) in enumerate(zip(poses,matrices,strict=True)):
        inverse = cv2.invertAffineTransform(matrix)
        for p in pose.landmarks:
            if 0 <= p.index < 33 and point_confidence(p) >= .5 and 0 <= p.x <= 1 and 0 <= p.y <= 1:
                output[i,p.index] = inverse @ [p.x*width,p.y*height,1.]
    return output / np.hypot(width,height)


def references(case, times):
    phase = []
    spans = [Interval(a,b,c,1.) for a,b,c in case.get("phases", [])]
    for time in times:
        phase.append(next((row.label for row in spans if row.start_ms+180 <= time < row.end_ms-180), None))
    return spans, phase


def run_count(case, poses, times, ids, dims, predictor=None):
    profile = PROFILES[case["exercise"]]
    extractor, counter = FeatureExtractor(), RepCounter(profile)
    predictions, accepted = [], []
    angles = {}
    windows = CausalWindows(predictor.spec) if predictor is not None else None
    for pose,time,i in zip(poses,times,ids,strict=True):
        features = extractor.extract(i,time,pose.landmarks,*dims)
        counter.update(features,pose.landmarks)
        angles[i] = features.joints
        if windows is not None:
            for window in windows.push(time,frame_vector(features,pose.landmarks,*dims)):
                enough = np.isfinite(window.values).mean() >= predictor.min_coverage
                p = predictor.probabilities(window.values[None])[0]
                prediction = CLASSES[int(p.argmax())] if enough and p.max() >= predictor.confidence else "unknown"
                accepted.append(prediction != "unknown")
                predictions.append(prediction)
    errors = []
    if path := case.get("angle_reference"):
        with Path(path).open(encoding="utf8") as stream:
            for row in csv.DictReader(stream):
                value = angles.get(int(row["frame"]),{}).get(row["joint"])
                if value is not None and value.raw_deg is not None:
                    reference = joint_angle(*[(float(row[f"{key}x"]),float(row[f"{key}y"])) for key in "abc"])
                    errors.append(abs(reference-value.raw_deg))
    return {"repetitions":counter.repetitions,"reference_reps":case.get("repetitions"),
            "angle_mae_deg":mean(errors) if errors else None,"angle_refs_matched":len(errors),
            "windows":len(predictions),"exercise_correct_windows":predictions.count(case["exercise"]),
            "classification_coverage":mean(accepted) if accepted else None,"predictions":predictions}


def pose_metrics(case, data, poses, *, timing, reference=None, predictor=None, baseline_coords=None, baseline_angles=None):
    w,h,times,ids,_,_,maps,details = data
    coords = ml_array(poses,w,h,maps)
    # Phase references supply quiet intervals. Three-point second differences are a stability proxy.
    _, labels = references(case,times)
    quiet = np.array([name=="rest" for name in labels])
    rest_mask = quiet[:-2] & quiet[1:-1] & quiet[2:]
    delta = np.linalg.norm(coords[2:]-2*coords[1:-1]+coords[:-2],axis=2)[rest_mask]
    jitter = delta[np.isfinite(delta)]
    output = {**run_count(case,poses,times,ids,(w,h),predictor), **details,
              "frames":len(times),"landmark_coverage":float(np.isfinite(coords[...,0]).mean()),
              "rest_second_difference_median_image_diagonal":float(np.median(jitter)) if jitter.size else None,
              "rest_second_difference_samples":int(jitter.size),
              "pose_p50_ms":float(np.median(data[5])),"filter_p50_ms":float(np.median(timing)) if len(timing) else 0.,
              "pose_p95_ms":float(np.percentile(data[5],95))}
    if baseline_coords is not None:
        delta = np.linalg.norm(coords-baseline_coords,axis=2)
        paired = delta[np.isfinite(delta)]
        output["clean_agreement_median_image_diagonal"] = float(np.median(paired)) if paired.size else None
        output["clean_agreement_pairs"] = int(paired.size)
    if baseline_angles is not None:
        profile = PROFILES[case["exercise"]]
        name = f"right_{profile.primary_joint}"
        base = baseline_angles
        current = raw_trajectory(poses,times,ids,w,h,name)
        offsets = []
        for lag in range(-4,5):
            x,y = (base[:-lag],current[lag:]) if lag>0 else (base[-lag:],current[:lag]) if lag<0 else (base,current)
            finite = np.isfinite(x)&np.isfinite(y)
            if finite.sum() >= 15 and np.std(x[finite])>4 and np.std(y[finite])>4:
                offsets.append((float(np.corrcoef(x[finite],y[finite])[0,1]),lag))
        if offsets:
            cor,lag = max(offsets,key=lambda row:(row[0],-abs(row[1])))
            output["lag_relative_to_video_baseline_ms"] = float(lag*np.median(np.diff(times)))
            output["lag_peak_correlation"] = cor
    return output


def raw_trajectory(poses,times,ids,w,h,name):
    extractor=FeatureExtractor()
    values = [extractor.extract(i,time,p.landmarks,w,h).joints[name].raw_deg
              for i,time,p in zip(ids,times,poses,strict=True)]
    return np.array(values,float)


def temporal_scores(case, data):
    w,h,times,ids,poses,*_ = data
    spans, truth = references(case,times)
    coach, extractor = MovementCoach(), FeatureExtractor()
    sequence = [coach.observe(case["exercise"],extractor.extract(i,t,p.landmarks,w,h),p,w,h)
                for i,t,p in zip(ids,times,poses,strict=True)]
    angles = [s.phase.angle_deg for s in sequence]
    speeds = [s.phase.velocity_deg_s for s in sequence]
    exercise = case["exercise"]
    methods = {"phase8_state":[s.phase.label for s in sequence],
               "velocity":[velocity_baseline(exercise,v) for v in speeds],
               "adaptive":adaptive_phases(exercise,angles,speeds,times),
               "hysteresis":adaptive_phases(exercise,angles,speeds,times,hysteresis=True),
               "causal_hmm":phase_hmm(exercise,angles,speeds,offline=False),
               "offline_hmm":phase_hmm(exercise,angles,speeds,offline=True),
               "offline_dtw":template_dtw(exercise,angles,speeds)}
    saved = {}
    for method, pred in methods.items():
        timeline = Timeline()
        for t,label in zip(times,pred,strict=True):
            timeline.update(t,label)
        predicted = timeline.result(times[-1])
        bounds = internal_boundaries(spans,predicted)
        pairs = []
        used = set()
        for a,b in zip(spans,spans[1:]):
            if a.end_ms != b.start_ms or a.label == b.label:
                continue
            options = [(abs(right.start_ms-b.start_ms),right.start_ms) for left,right in zip(predicted,predicted[1:])
                       if left.label==a.label and right.label==b.label and right.start_ms not in used
                       and abs(right.start_ms-b.start_ms)<=850]
            if options:
                _, t = min(options)
                used.add(t)
                pairs.append(t-b.start_ms)
        saved[method]={"scored_predictions":[p for r,p in zip(truth,pred) if r is not None],
                       "boundaries":bounds,"greedy_signed_boundary_delays_ms":pairs}
    view_samples = []
    if case.get("view"):
        aggregators = ViewSmoother(), ViewSmoother()
        next_sample = 0
        for p,s in zip(poses,sequence,strict=True):
            t=s.phase.timestamp_ms
            xy=evidence(p,w,h)
            world=evidence(p,w,h,world=True)
            result={"phase8":(s.view.label,s.view.confidence),"2d":classify(*xy),"3d":classify(*world),
                    "temporal_2d":aggregators[0].update(t,*xy),"temporal_3d":aggregators[1].update(t,*world)}
            if t >= next_sample:
                view_samples.append(result)
                next_sample=t+250
    return {"truth":[r for r in truth if r is not None],"predictions":saved,"views":view_samples}


def summarize(cohort, rows):
    methods = next(iter(rows.values()))["predictions"]
    truth = [label for case in rows.values() for label in case["truth"]]
    lookup = {case["id"]: case.get("group",case.get("source_id",case["id"])) for case in cohort}
    groups = [lookup[name] for name,case in rows.items() for _ in case["truth"]]
    baseline = np.array([label for c in rows.values() for label in c["predictions"]["velocity"]["scored_predictions"]])
    arr = np.array(truth)
    phases = {}
    for method in methods:
        observed = [label for case in rows.values() for label in case["predictions"][method]["scored_predictions"]]
        result = frame_metrics(truth,observed,PHASES)
        observed = np.array(observed)
        result["per_class_recall"] = {label:float((observed[arr==label]==label).mean()) if (arr==label).any() else None for label in PHASES}
        refs = [c["predictions"][method]["boundaries"] for c in rows.values()]
        match = sum(x["matches"] for x in refs)
        delays=[v for c in rows.values() for v in c["predictions"][method]["greedy_signed_boundary_delays_ms"]]
        result.update({"matched_boundaries":match,"reference_boundaries":sum(x["reference_changes"] for x in refs),
                       "boundary_mae_ms":sum(x["absolute_error_sum_ms"] for x in refs)/match if match else None,
                       "median_signed_greedy_delay_ms":float(np.median(delays)) if delays else None,
                       "paired_macro_f1_delta_vs_velocity":paired_bootstrap(groups,lambda i: f1_score(arr[i],observed[i],labels=np.unique(arr[i]),average="macro",zero_division=0)
                                                                           -f1_score(arr[i],baseline[i],labels=np.unique(arr[i]),average="macro",zero_division=0),draws=300)})
        phases[method]=result
    views=[(row["view"], sample) for row in cohort if row.get("view") for sample in rows[row["id"]]["views"]]
    expected=[label for label,_ in views]
    viewpoint={}
    for method in views[0][1]:
        pred,conf=zip(*(sample[method] for _,sample in views),strict=True)
        viewpoint[method]={**frame_metrics(expected,list(pred),VIEWS),
                           "confidence_vs_coverage":selective_curve(expected,pred,conf,[0.,.50,.65,.80,.90])}
    return {"historical_phase":phases,"historical_viewpoint":viewpoint}


def apply_filter(mode, times, poses):
    if mode == "raw":
        return poses, []
    if mode in ("interpolate", "savgol"):
        clock = perf_counter_ns()
        changed = offline_landmarks(times, poses, interpolate=mode == "interpolate", savgol=mode == "savgol")
        return changed, [(perf_counter_ns() - clock) / len(poses) / 1e6]
    changed, timing = [], []
    filt = LandmarkFilter(mode)
    for time, pose in zip(times, poses, strict=True):
        clock = perf_counter_ns()
        changed.append(filt.update(time, pose))
        timing.append((perf_counter_ns() - clock) / 1e6)
    return changed, timing


def paired_filter_stress(cohort, model):
    output = {}
    for name in ("motion", "occlusion", "rotation"):
        rows = {}
        for case in cohort:
            data = collect(case, model, Corruption(name, 2), stride=3)
            _, _, times, _, poses, *_ = data
            rows[case["id"]] = {}
            for mode in ("raw", "confidence", "one-euro", "kalman", "fusion", "interpolate", "savgol"):
                changed, timing = apply_filter(mode, times, poses)
                result = pose_metrics(case, data, changed, timing=timing)
                keys = ("repetitions", "reference_reps", "landmark_coverage", "filter_p50_ms")
                rows[case["id"]][mode] = {key: result[key] for key in keys}
        output[name] = {
            "per_case": rows,
            "count_mae": {mode: mean(abs(r[mode]["repetitions"] - r[mode]["reference_reps"]) for r in rows.values())
                          for mode in next(iter(rows.values()))},
        }
    return output


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--cohort",type=Path,default=Path("evaluation/results/phase8_reviewed_cohort.json"))
    parser.add_argument("--pose",type=Path,default=Path("models/pose_landmarker_lite.task"))
    parser.add_argument("--model",type=Path,default=Path("artifacts/phase4/models/logistic.pt"))
    parser.add_argument("--mode",choices=("filters","corruptions","stress"),required=True)
    args=parser.parse_args()
    cv2.setNumThreads(2)
    cohort=[r for r in read_json(args.cohort)["clips"] if not r.get("segmentation_only")]
    if args.mode == "stress":
        reviewed = [row for row in cohort if row["repetitions"] is not None]
        write_json(args.output, {"evidence": "matched severe impairments on historical footage",
                                 "cohort_sha256": file_digest(args.cohort),
                                 "comparisons": paired_filter_stress(reviewed, args.pose)})
        return
    predictor=None
    if args.mode=="corruptions":
        from fitvision.recognition.models import load_predictor
        predictor=load_predictor(args.model)
        cohort=[r for r in cohort if r["repetitions"] is not None]
    results,temporal={},{}
    for case in cohort:
        data=collect(case,args.pose,Corruption(),stride=3 if predictor else 2)
        w,h,times,ids,poses,_,maps,_=data
        base=ml_array(poses,w,h,maps)
        name=f"right_{PROFILES[case['exercise']].primary_joint}"
        angle=raw_trajectory(poses,times,ids,w,h,name)
        rows={"clean":pose_metrics(case,data,poses,timing=[],predictor=predictor)}
        if predictor:
            for variant in conditions()[1:]:
                altered=collect(case,args.pose,variant,stride=3)
                if altered[2]!=times:
                    raise ValueError("Clean and corrupted timing differs.")
                rows[f"{variant.name}-{variant.severity}"]=pose_metrics(case,altered,altered[4],timing=[],baseline_coords=base,predictor=predictor)
        else:
            for mode in ("confidence","one-euro","kalman","fusion","interpolate","savgol"):
                changed,timing=apply_filter(mode,times,poses)
                rows[mode]=pose_metrics(case,data,changed,timing=timing,baseline_angles=angle)
            for crop in (False,True):
                changed=collect(case,args.pose,Corruption(),roi=crop)
                rows["adaptive-roi" if crop else "image-full"]=pose_metrics(case,changed,changed[4],timing=[],baseline_angles=angle)
            temporal[case["id"]]=temporal_scores(case,data)
        results[case["id"]]=rows
        print(case["id"],args.mode,"complete",flush=True)
    report={"evidence":"historical diagnostic" if not predictor else "matched synthetic corruptions on historical real footage",
            "cohort_sha256":file_digest(args.cohort),"methods":results}
    names=next(iter(results.values())).keys()
    aggregated=[]
    for name in names:
        r=[x[name] for x in results.values()]
        known=[x for x in r if x["reference_reps"] is not None]
        aggregated.append({"method":name,"coverage":mean(x["landmark_coverage"] for x in r),
                           "count_mae":mean(abs(x["repetitions"]-x["reference_reps"]) for x in known),
                           "latency_ms":mean(x["pose_p50_ms"]+x["filter_p50_ms"] for x in r),
                           "recognition_window_accuracy":sum(x["exercise_correct_windows"] for x in r)/sum(x["windows"] for x in r) if predictor else None})
    report["summary"]=aggregated
    if temporal:
        scored=[{**r,"accuracy":-r["count_mae"]} for r in aggregated]
        report["count_error_latency_frontier"]=pareto(scored,accuracy="accuracy",latency="latency_ms")
        report.update(summarize(cohort,temporal))
    write_json(args.output,report)


if __name__=="__main__":
    main()

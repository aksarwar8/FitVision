"""Reviewed temporal spans and causal phase training examples."""
from collections import Counter, defaultdict

import numpy as np

LABELS=("eccentric","concentric","transition","pause","rest","unknown")


def phase_targets(timestamps, intervals, *, stop_ms=None):
    times=np.asarray(timestamps)
    if times.ndim!=1 or not np.isfinite(times).all() or (np.diff(times)<=0).any() or (times<0).any():
        raise ValueError("Frame times must be finite, nonnegative and strictly increasing.")
    target=np.full(len(times),-1,dtype=np.int64)
    previous=0
    for start,end,label in intervals:
        if (not np.isfinite((start,end)).all() or start<previous or end<=start
                or label not in LABELS or (stop_ms is not None and end>stop_ms)):
            raise ValueError("Expected ordered, disjoint, named half-open spans inside the clip.")
        target[(times>=start)&(times<end)]=LABELS.index(label)
        previous=end
    return target


def readiness(rows, minimum_groups):
    counts=defaultdict(Counter)
    groups=defaultdict(lambda:defaultdict(set))
    owners={}
    for item in rows:
        role=item["role"]
        if role not in minimum_groups:
            raise ValueError(f"Unregistered phase role: {role}")
        source,subject=item["source_group"],item["subject_group"]
        for key in (("source",source),("subject",subject)):
            if not key[1] or owners.setdefault(key,role)!=role:
                raise ValueError("Phase annotation crosses roles or lacks provenance.")
        phase_targets([],item["phases"],stop_ms=item["stop_ms"])
        if item["review_status"]!="reviewed":
            continue
        for begin,end,label in item["phases"]:
            counts[role][label]+=end-begin
            groups[role][label].add(source)
    report={role:{label:{"groups":len(groups[role][label]),"reviewed_ms":counts[role][label]}
                  for label in LABELS} for role in minimum_groups}
    sufficient=all(report[role][label]["groups"]>=minimum_groups[role]
                   for role in report for label in LABELS)
    return {"readiness_by_role":report,"ready_to_train_and_compare":sufficient}


def causal_windows(features, times, spans, steps=20):
    """Reuse recent samples only, and omit frames without explicit reviewer labels."""
    matrix=np.asarray(features,dtype=np.float32)
    if matrix.ndim!=2 or len(matrix)!=len(times) or steps<2:
        raise ValueError("Expected aligned feature frames and a causal context of at least two samples.")
    target=phase_targets(times,spans)
    endpoints=np.flatnonzero(target[steps-1:]>=0)+steps-1
    if not len(endpoints):
        return np.zeros((0,steps,matrix.shape[1]),np.float32),target[endpoints],endpoints
    return np.stack([matrix[i-steps+1:i+1] for i in endpoints]),target[endpoints],endpoints


def boundary_report(times, truth, prediction, tolerance_ms=500):
    """Count same-label directed transitions once and retain signed causal delay."""
    times=np.asarray(times)
    truth,prediction=np.asarray(truth),np.asarray(prediction)
    if not len(times)==len(truth)==len(prediction) or tolerance_ms<0:
        raise ValueError("Boundary arrays must align.")
    observed=np.flatnonzero((prediction[1:]!=prediction[:-1]) & (truth[1:]>=0) & (truth[:-1]>=0))+1
    named=np.flatnonzero((truth[1:]!=truth[:-1]) & (truth[1:]>=0) & (truth[:-1]>=0))+1
    available=set(observed)
    errors=[]
    for i in named:
        matches=[j for j in available if np.array_equal(prediction[j-1:j+1],truth[i-1:i+1])
                 and abs(times[j]-times[i])<=tolerance_ms]
        if matches:
            j=min(matches,key=lambda j:(abs(times[i]-times[j]),j))
            available.remove(j)
            errors.append(float(times[j]-times[i]))
    return {"boundaries":len(named),"predicted":len(observed),"matched":len(errors),
            "boundary_mae_ms":float(np.mean(np.abs(errors))) if errors else None,
            "signed_delay_ms":float(np.median(errors)) if errors else None,
            "boundary_recall":len(errors)/len(named) if len(named) else None}

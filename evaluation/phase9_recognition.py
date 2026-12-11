"""Grouped classifier, feature ablation and open-set calibration study."""

import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.metrics import confusion_matrix, f1_score

from fitvision.equipment.sources import file_digest, read_json, write_json
from fitvision.recognition.dataset import Segment, prepare
from fitvision.recognition.models import load_predictor
from fitvision.recognition.sequence import CLASSES, WindowSpec
from fitvision.research.recognition import FEATURE_ARMS, fit_classifier
from fitvision.research.statistics import paired_bootstrap, pareto
from fitvision.research.temporal import calibrated

ARMS=tuple((k,"v1") for k in ("logistic","forest","lightgbm","gru","tcn"))+tuple(
    ("logistic",feature) for feature in FEATURE_ARMS if feature!="v1")


def make_windows(inventory,output,pose,root=None):
    if output.exists():
        raise FileExistsError(output)
    rows=read_json(inventory)
    paths=[((root or Path.cwd())/r["video"]).resolve() for r in rows]
    for path,row in zip(paths,rows,strict=True):
        if file_digest(path)!=row["sha256"]:
            raise ValueError(f"Reference changed: {path}")
    prepare([Segment(path,row["source_id"],row["subject_id"],"test",row["label"],row.get("view","unspecified"),
                     row["license"],row.get("start_ms",0),row.get("end_ms"))
             for row,path in zip(rows,paths,strict=True)],pose,output,WindowSpec())


def grouped(x):
    return np.array([subject or source for subject,source in zip(x["subject"],x["source"],strict=True)])


def check_splits(archive):
    for key in ("subject","source"):
        for value in set(archive[key]):
            if not value or len(set(archive["split"][archive[key]==value]))!=1:
                raise ValueError(f"Missing or leaking {key} {value!r}.")


def macro(y,p):
    return f1_score(y,p,labels=np.unique(y),average="macro",zero_division=0)


def details(y,p,confidence,threshold,groups,baseline=None,unknown=None):
    forced=p.argmax(axis=-1)
    accepted=confidence>=threshold
    chosen=np.where(accepted,forced,4)
    row={"windows":len(y),"groups":len(set(groups)),"forced_macro_f1":macro(y,forced),
         "macro_f1_with_abstention":macro(y,chosen),"coverage":float(accepted.mean()),
         "accuracy":float((chosen==y).mean()),"confusion_rows_truth":confusion_matrix(y,chosen,labels=range(5)).tolist()}
    row["coverage_curve"]=[{"threshold":t,"coverage":float((confidence>=t).mean()),
                            "selective_accuracy":float((forced[confidence>=t]==y[confidence>=t]).mean())
                            if (confidence>=t).any() else None} for t in (.4,.55,.7,.85,.95)]
    if unknown is not None and unknown.any():
        row["unsupported_acceptance_as_exercise"]=float((chosen[unknown]<3).mean())
        row["unsupported_windows"]=int(unknown.sum())
    if baseline is not None:
        row["delta_forced_macro_f1_vs_frozen_v1"]=paired_bootstrap(groups,lambda i:macro(y[i],forced[i])-macro(y[i],baseline[i]),draws=350)
    return row


def measure(model, splits, validation, target, base):
    val=model(validation)
    temperature=float(minimize_scalar(lambda t:-np.log(calibrated(val,t)[np.arange(len(target)),target]).mean(),
                                     bounds=(.3,4.),method="bounded").x)
    val=calibrated(val,temperature)
    conf=val.max(axis=1)
    threshold=max((.4,.5,.6,.7,.8,.9),key=lambda t:(macro(target,np.where(conf>=t,val.argmax(1),4)), -t))
    rows={}
    for name,fold in splits.items():
        values,y=fold["values"],fold["y"]
        start=perf_counter_ns()
        p=calibrated(model(values),temperature)
        cpu_ms=(perf_counter_ns()-start)/len(y)/1e6
        rows[name]=details(y,p,p.max(1),threshold,grouped(fold),baseline=base.get(name))
        rows[name]["batched_predict_ms_per_window"]=cpu_ms
    return {"temperature":temperature,"validation_selected_threshold":threshold,
            "validation_nll":float(-np.log(val[np.arange(len(target)),target]).mean()),"cohorts":rows}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--development",type=Path,default=Path("artifacts/phase4/mmfit-windows.npz"))
    parser.add_argument("--frozen",type=Path,default=Path("artifacts/phase4/models/logistic.pt"))
    parser.add_argument("--external",type=Path,default=Path("artifacts/real-validation/recognition-external/windows.npz"))
    parser.add_argument("--independent",type=Path)
    parser.add_argument("--same-subject-diagnostic",type=Path)
    args=parser.parse_args()
    with np.load(args.development,allow_pickle=False) as loaded:
        data={key:loaded[key] for key in ("values","y","split","subject","source")}
    check_splits(data)
    folds={name:{key:value[data["split"]==name] for key,value in data.items()} for name in ("train","val","test")}
    cohorts={"historical_internal":folds["test"]}
    for name,path in (("historical_external",args.external),("fresh_external",args.independent),
                      ("fresh_same_subject_sessions",args.same_subject_diagnostic)):
        if path is None:
            continue
        with np.load(path,allow_pickle=False) as loaded:
            item={key:loaded[key] for key in ("values","y","split","subject","source")}
        if set(item["split"])!={"test"}:
            raise ValueError("Additional cohorts must be evaluation-only.")
        if name=="fresh_external":
            for key in ("subject","source"):
                prior=set(data[key])|set(cohorts.get("historical_external",{}).get(key,[]))
                if not set(item[key]).isdisjoint(prior) or "" in item[key]:
                    raise ValueError(f"Fresh cohort has shared or missing {key}.")
        cohorts[name]=item
    frozen=load_predictor(args.frozen)
    baseline={}
    old={}
    for name,fold in cohorts.items():
        p=frozen.probabilities(fold["values"])
        baseline[name]=p.argmax(1)
        conf=np.where(np.isfinite(fold["values"]).mean(axis=(1,2))>=frozen.min_coverage,p.max(1),0.)
        old[name]=details(fold["y"],p,conf,frozen.confidence,grouped(fold))
    results={"frozen_v1":{"cohorts":old}}
    validation, val_y=folds["val"]["values"],folds["val"]["y"]
    for model,features in ARMS:
        inference,epoch=fit_classifier(model,features,folds["train"]["values"],folds["train"]["y"],validation,val_y)
        result=measure(inference,cohorts,validation,val_y,baseline)
        result["validation_selected_epoch"]=epoch
        results[f"{model}/{features}"]=result
        print(model,features,"complete",flush=True)
    fronts={}
    for name in cohorts:
        rows=[{"method":k,"forced_macro_f1":r["cohorts"][name]["forced_macro_f1"],
               "ms":r["cohorts"][name]["batched_predict_ms_per_window"]} for k,r in results.items() if k!="frozen_v1"]
        fronts[name]=pareto(rows,accuracy="forced_macro_f1",latency="ms")
    counts={split:{"subjects":len(set(v["subject"])),"sources":len(set(v["source"])),"class_counts":dict(Counter(
        CLASSES[i] for i in v["y"])),"observed_feature_fraction":float(np.isfinite(v["values"]).mean())}
            for split,v in {**folds,**cohorts}.items()}
    write_json(args.output,{"training_sha256":file_digest(args.development),"baseline_sha256":file_digest(args.frozen),
                            "cohort_counts":counts,"models":results,"latency_frontiers":fronts})


if __name__=="__main__":
    main()

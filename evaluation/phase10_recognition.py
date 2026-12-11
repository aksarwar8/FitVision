"""Train and freeze six CPU arms, then score only the locked independent cohort."""

import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from sklearn.metrics import confusion_matrix
import torch

from fitvision.dataset_training.contracts import (
    canonical_digest, check_artifacts, freeze_policy, verify_lock, verify_window_roles)
from fitvision.dataset_training.models import network
from fitvision.dataset_training.training import ARMS, encode, fit, load_inference, macro, seed_cpu
from fitvision.equipment.sources import file_digest, read_json, write_json
from fitvision.recognition.models import load_predictor
from fitvision.recognition.sequence import CLASSES, FeatureScale
from fitvision.research.statistics import paired_bootstrap, pareto
from fitvision.research.temporal import calibrated

FIELDS = ("values","y","source","subject")


def archive(path, split):
    with np.load(path,allow_pickle=False) as raw:
        available=raw["split"]==split if split else np.ones(len(raw["y"]),bool)
        return {key:raw[key][available] for key in FIELDS}


def development(config):
    roles={}
    for role,entries in config["roles"].items():
        if role not in ("train","validation","calibration"):
            raise ValueError("Test data cannot enter the training process.")
        slices=[]
        for entry in entries:
            check_artifacts({entry["archive"]:entry["sha256"]})
            slices.append(archive(Path(entry["archive"]),entry.get("split")))
        roles[role]={key:np.concatenate([part[key] for part in slices]) for key in FIELDS}
    if set(roles)!={"train","validation","calibration"}:
        raise ValueError("Train, validation and calibration must be distinct.")
    verify_window_roles(roles)
    return roles


def export_selected(arm, output, raw_examples):
    import onnxruntime as ort
    from torch import nn
    folder=output/arm
    with np.load(folder/"scale.npz",allow_pickle=False) as x:
        scale=FeatureScale(x["mean"],x["std"])
    x=encode(scale,raw_examples,arm)
    if arm=="lightgbm":
        # LightGBM is retained as an independent CPU comparison, and may be selected.
        # Export tree ensembles only through a compatible converter installed explicitly.
        return {"arm":arm,"status":"native-ensemble-checkpoint","export":"ONNX applies to frozen neural and logistic arms"}
    if arm=="logistic":
        model=nn.Linear(x.shape[-1],len(CLASSES))
        with np.load(folder/"model.npz",allow_pickle=False) as p, torch.no_grad():
            model.weight.copy_(torch.from_numpy(p["weight"]))
            model.bias.copy_(torch.from_numpy(p["bias"]))
    else:
        state=torch.load(folder/"model.pt",weights_only=True)
        model=network(arm,x.shape[-1],state["width"],len(CLASSES),state["steps"])
        model.load_state_dict(state["state"])
    deployed=nn.Sequential(model.eval(),nn.Softmax(dim=-1)).eval()
    onnx_path=folder/"model.onnx"
    torch.onnx.export(deployed,torch.from_numpy(x[:1]),str(onnx_path),input_names=["encoded_window"],
                      output_names=["probabilities"],dynamic_axes={"encoded_window":{0:"batch"},"probabilities":{0:"batch"}},
                      opset_version=17,dynamo=False)
    options=ort.SessionOptions()
    options.intra_op_num_threads=1
    options.inter_op_num_threads=1
    ort_model=ort.InferenceSession(str(onnx_path),sess_options=options,providers=["CPUExecutionProvider"])
    ref=load_inference(arm,folder)(raw_examples)
    observed=ort_model.run(None,{"encoded_window":x})[0]
    max_error=float(np.max(abs(observed-ref)))
    if max_error>1e-5 or not np.array_equal(ref.argmax(1),observed.argmax(1)):
        raise ValueError("ONNX/PyTorch parity failed on validation examples.")
    calls=[]
    for row in x:
        start=perf_counter_ns()
        ort_model.run(None,{"encoded_window":row[None]})
        calls.append((perf_counter_ns()-start)/1e6)
    return {"arm":arm,"status":"exported","model_sha256":file_digest(onnx_path),"validation_windows":len(x),
            "max_probability_error":max_error,"same_top_class":True,
            "ort_p50_ms":float(np.median(calls)),"ort_p95_ms":float(np.percentile(calls,95)),
            "scope":"encoded-window predictor; use the locked scale and feature transform"}


def train(args):
    config=read_json(args.config)
    sets=development(config)
    args.output.mkdir(parents=True,exist_ok=False)
    metrics={arm:fit(arm,sets["train"],sets["validation"],sets["calibration"],args.output/arm,config["training"])
             for arm in ARMS}
    selected=max(metrics,key=lambda arm:(metrics[arm]["validation_macro_f1"],arm))
    export_names=tuple(dict.fromkeys(("logistic",selected,"transformer","skeleton-graph")))
    exports=[export_selected(arm,args.output,sets["validation"]["values"][:40]) for arm in export_names]
    report={"data_version":canonical_digest(config["roles"]),"roles":{role:{
        "windows":len(data["y"]),"subjects":len(set(data["subject"])),"recordings":len(set(data["source"])),
        "classes":dict(Counter(CLASSES[i] for i in data["y"]))} for role,data in sets.items()},
        "training":config["training"],"selected_arm":selected,"models":metrics,"exports":exports}
    write_json(args.output/"training.json",report)
    paths=[p for arm in ARMS for p in (args.output/arm).iterdir() if p.is_file()]
    paths += [args.config,args.output/"training.json"]
    dataset={"development_sha256":report["data_version"],"fresh_manifest_sha256":file_digest(args.test_manifest)}
    freeze_policy(args.output/"frozen.json",dataset=dataset,policy=args.policy,
                  selection={"candidate":selected,"arms":list(ARMS),"test_coverage_minimum":config["coverage_minimum"]},
                  artifacts={str(p):file_digest(p) for p in paths})
    print("Validation-selected arm:",selected,flush=True)


def summarized(data, probability, confidence, threshold, support):
    y=data["y"]
    top=probability.argmax(1)
    chosen=np.where(confidence>=threshold,top,4)
    mask=chosen!=4
    unsupported=support=="unsupported"
    return {"forced_macro_f1":macro(y,top),"macro_f1":macro(y,chosen),"coverage":float(mask.mean()),
            "accuracy":float((chosen==y).mean()),
            "per_class_recall":{CLASSES[i]:float((chosen[y==i]==i).mean()) if (y==i).any() else None for i in range(len(CLASSES))},
            "unsupported_accepted_as_exercise":float((chosen[unsupported]<3).mean()) if unsupported.any() else None,
            "unsupported_windows":int(unsupported.sum()),"rest_windows":int((support=="rest").sum()),
            "confusion_rows_truth":confusion_matrix(y,chosen,labels=range(5)).tolist(),
            "selective_accuracy":float((chosen[mask]==y[mask]).mean()) if mask.any() else None}, chosen


def evaluate(args):
    config=read_json(args.config)
    check_artifacts({config["baseline"]:config["baseline_sha256"]})
    training_report=read_json(args.run/"training.json")
    dataset={"development_sha256":canonical_digest(config["roles"]),"fresh_manifest_sha256":file_digest(args.test_manifest)}
    frozen=verify_lock(args.run/"frozen.json",dataset,args.policy)
    manifest=read_json(args.test_manifest)
    check_artifacts({r["video"]:r["sha256"] for r in manifest})
    marker=args.run/"test-opened.json"
    if marker.exists():
        raise FileExistsError("This frozen run already opened its independent cohort.")
    with np.load(args.test_windows,allow_pickle=False) as f:
        data={key:f[key] for key in FIELDS}
        source_indices=f["segment"]
    if set(source_indices)!=set(range(len(manifest))):
        raise ValueError("Every reviewed independent clip must contribute windows.")
    for i,row in enumerate(manifest):
        matches=source_indices==i
        if (set(data["source"][matches])!={row["source_id"]} or set(data["subject"][matches])!={row["subject_id"]}
                or set(data["y"][matches])!={CLASSES.index(row["label"])}):
            raise ValueError("Prepared windows do not match reviewed media records.")
    verify_window_roles({**development(config),"test":data})
    write_json(marker,{"frozen_sha256":file_digest(args.run/"frozen.json"),
                       "test_windows_sha256":file_digest(args.test_windows)})
    support=np.asarray([manifest[i].get("subtype","active") for i in source_indices])
    validity=np.isfinite(data["values"]).mean(axis=(1,2))
    seed_cpu(config["training"]["seed"])
    old=load_predictor(Path(config["baseline"]))
    prior=old.probabilities(data["values"])
    old_conf=np.where(validity>=old.min_coverage,prior.max(1),0.)
    metrics,baseline_predictions=summarized(data,prior,old_conf,old.confidence,support)
    results={"frozen_v1":metrics}
    groups=data["source"]
    for arm in frozen["selection"]["arms"]:
        predict=load_inference(arm,args.run/arm)
        row=training_report["models"][arm]
        p=calibrated(predict(data["values"]),row["temperature"])
        confident=np.where(validity>=frozen["selection"]["test_coverage_minimum"],p.max(1),0.)
        result,pred=summarized(data,p,confident,row["threshold"],support)
        result["paired_macro_f1_delta"]=paired_bootstrap(groups,
            lambda i:macro(data["y"][i],pred[i])-macro(data["y"][i],baseline_predictions[i]),draws=1000)
        forced=p.argmax(1)
        old_forced=prior.argmax(1)
        result["paired_forced_macro_f1_delta"]=paired_bootstrap(groups,
            lambda i:macro(data["y"][i],forced[i])-macro(data["y"][i],old_forced[i]),draws=1000)
        times=[]
        for window in data["values"]:
            start=perf_counter_ns()
            predict(window[None])
            times.append((perf_counter_ns()-start)/1e6)
        result["cpu_predict_p50_ms"]=float(np.median(times))
        result["cpu_predict_p95_ms"]=float(np.percentile(times,95))
        results[arm]=result
    publish=[{"arm":key,"macro_f1":val["macro_f1"],"p95_ms":val["cpu_predict_p95_ms"]}
             for key,val in results.items() if key!="frozen_v1"]
    class_groups={label:len(set(data["source"][data["y"]==i])) for i,label in enumerate(CLASSES)}
    policy=read_json(args.policy)["recognition"]
    candidate=results[frozen["selection"]["candidate"]]
    interval=candidate["paired_forced_macro_f1_delta"]["percentile_95"]
    gates={"all_classes_have_minimum_source_groups":min(class_groups.values())>=policy["min_test_groups_per_class"],
           "minimum_gain":candidate["macro_f1"]-metrics["macro_f1"]>=policy["minimum_pairwise_gain"],
           "paired_interval_lower_positive":interval is not None and interval[0]>policy["paired_forced_ci_lower_gt"],
           "minimum_coverage":candidate["coverage"]>=policy["min_coverage"],
           "p95_latency":candidate["cpu_predict_p95_ms"]<=policy["maximum_p95_ms_per_window"],
           "unsupported_rejection":candidate["unsupported_accepted_as_exercise"] is not None
           and candidate["unsupported_accepted_as_exercise"]<=policy["unsupported_acceptance_upper_bound"]}
    write_json(args.output,{"evaluation_windows":len(data["y"]),"classes":list(CLASSES),
             "class_groups":class_groups,"recordings":len(set(groups)),"subjects":len(set(data["subject"])),
             "class_counts":dict(Counter(CLASSES[i] for i in data["y"])),
             "frozen_validation_winner":frozen["selection"]["candidate"],"models":results,
             "latency_frontier":pareto(publish,accuracy="macro_f1",latency="p95_ms"),"promotion_gates":gates,
             "promoted":all(gates.values()),"opened_sha256":file_digest(marker)})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    for command in ("train","test"):
        arm=sub.add_parser(command)
        arm.add_argument("config",type=Path)
        arm.add_argument("test_manifest",type=Path)
        arm.add_argument("output",type=Path)
        arm.add_argument("--policy",type=Path,default=Path("evaluation/results/phase10_promotion_policy.json"))
        if command=="test":
            arm.add_argument("--run",type=Path,required=True)
            arm.add_argument("--test-windows",type=Path,required=True)
    args=parser.parse_args()
    train(args) if args.command=="train" else evaluate(args)


if __name__=="__main__":
    main()

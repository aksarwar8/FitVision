"""Use historical validation and a deliberately overlapping training memorization probe."""
import argparse
from collections import Counter
from pathlib import Path
import random
import shutil
from types import SimpleNamespace

import numpy as np

from evaluation.phase10_detector import RELEASES, parity
from fitvision.equipment import Box, CLASSES, DetectionConfig, YoloXDetector
from fitvision.equipment.calibration import class_counts
from fitvision.equipment.dataset import class_id, dataset_rows, parse_yolo, samples, to_yolo
from fitvision.equipment.detector import postprocess, preprocess
from fitvision.equipment.evaluation import evaluate
from fitvision.equipment.sources import file_digest, read_json, write_json
from fitvision.equipment.training import PRETRAINED_SHA256, train


def audit(root):
    result = {}
    for split in ("train", "val"):
        counts = Counter()
        shapes = set()
        error = 0.
        for sample in samples(root, dataset_rows(root), split):
            h, w = sample.image.shape[:2]
            shapes.add((w, h))
            counts["images"] += 1
            counts["negative_images"] += not sample.labels
            for cls, box in sample.labels:
                counts[CLASSES[cls]] += 1
                normalized = to_yolo(box, w, h)
                roundtrip = parse_yolo(" ".join(map(str, (cls, *normalized))), w, h)[1]
                error = max(error, max(abs(a-b) for a,b in zip(box.xyxy, roundtrip.xyxy, strict=True)))
            tensor, ratio = preprocess(sample.image, 320)
            if tensor.shape != (1, 3, 320, 320) or ratio != min(320/w, 320/h):
                raise ValueError("Unexpected serving resize.")
        result[split] = {"counts": counts, "original_dimensions": sorted(shapes), "max_xyxy_error_px": error}
    return result


def audit_coco(root, coco):
    comparison = {}
    for split in ("train","val"):
        original=read_json(coco/f"instances_{split}.json")
        images={row["file_name"].replace("\\","/").rsplit("/",1)[-1]:row["id"] for row in original["images"]}
        classes={row["id"]:class_id(row["name"]) for row in original["categories"]}
        boxes={identity:[] for identity in images.values()}
        for annotation in original["annotations"]:
            x,y,width,height=annotation["bbox"]
            boxes[annotation["image_id"]].append((classes[annotation["category_id"]],Box(x,y,x+width,y+height)))
        checked=0
        error=0.
        for sample in samples(root,dataset_rows(root),split):
            expected=boxes[images[sample.path.name]].copy()
            if len(expected)!=len(sample.labels):
                raise ValueError(f"Converted box count changed for {sample.path.name}.")
            for label,actual in sample.labels:
                candidates=[(max(abs(a-b) for a,b in zip(actual.xyxy,truth.xyxy,strict=True)),i)
                            for i,(cls,truth) in enumerate(expected) if label==cls]
                if not candidates:
                    raise ValueError(f"Converted class changed for {sample.path.name}.")
                delta,index=min(candidates)
                expected.pop(index)
                checked+=1
                error=max(error,delta)
        comparison[split]={"boxes_checked":checked,"maximum_xyxy_error_px":error,
                           "coco_sha256":file_digest(coco/f"instances_{split}.json")}
    return comparison


def compare(root, model, output, size):
    metrics = evaluate(root, model, output, size=size, split="val", backend="ort", threads=2,
                       confidence=.15, nms=.45, object_sizes=True, previews=0)
    runner = YoloXDetector(model, size, backend="ort", threads=2)
    score_rows = []
    for sample in samples(root, dataset_rows(root), "val"):
        image = sample.image
        x, ratio = preprocess(image, size)
        raw = runner.forward(x)
        h,w = image.shape[:2]
        low = postprocess(raw,w,h,ratio,DetectionConfig(.001,.45))
        score_rows.append({"image":sample.path.name,"raw_max_combined_score":float((raw[0,:,4]*raw[0,:,5:].max(1)).max()),
                           "maximum_same_class_iou":max((box.iou(d.box) for i,box in sample.labels
                                                         for d in low if d.class_id==i),default=0.),
                           "tp_at_001":sum(row[0] for row in class_counts(sample.labels,low))})
    report = {key:metrics[key] for key in ("map50","map50_95","per_class","operating_micro","cpu")}
    return {**report,"scores":score_rows,"model_sha256":file_digest(model)}


def export(checkpoint, target, size):
    from libreyolo import LibreYOLO

    model = LibreYOLO(str(checkpoint.resolve()), device="cpu")
    model.export(format="onnx", output_path=str(target.resolve()), imgsz=size, batch=1,
                 dynamic=False, simplify=False, opset=13, device="cpu")
    return target


def paired(args):
    cv_audit = audit(args.data)
    args.output.mkdir(parents=True, exist_ok=False)
    models = {}
    for label,path in args.model:
        model = export(path, args.output/f"{label}.onnx", 320) if path.suffix == ".pt" else path
        models[label] = compare(args.data, model, args.output/label, 320)
        if path.suffix == ".pt":
            models[label]["checkpoint_sha256"]=file_digest(path)
    write_json(args.output/"report.json",{"scope":"historical validation only","dataset_audit":cv_audit,
                                         "coco_conversion":audit_coco(args.data,args.coco) if args.coco else None,
                                         "input_size":320,"confidence":.15,"nms":.45,"models":models})


def overfit(args):
    import torch
    from libreyolo import LibreYOLO

    if file_digest(args.weights)!=PRETRAINED_SHA256:
        raise ValueError("Use the Phase 10 pinned Apache-2.0 Nano initialization.")
    torch.set_num_threads(2)
    torch.manual_seed(10)
    np.random.seed(10)
    random.seed(10)
    args.output.mkdir(parents=True, exist_ok=False)
    root = args.output/"memorization-data"
    selection = []
    for cls in range(len(CLASSES)):
        pool = [r for r in samples(args.data,dataset_rows(args.data),"train")
                if r.labels and {i for i,_ in r.labels}=={cls}]
        # Large visible examples deliberately reduce ambiguity in this wiring test.
        pool.sort(key=lambda r: -sum(box.xywh[2]*box.xywh[3]/np.prod(r.image.shape[:2]) for _,box in r.labels))
        selection.extend(pool[:2])
    for folder in ("images/val","labels/val"):
        (root/folder).mkdir(parents=True)
    records = []
    for sample in selection:
        name = sample.path.name
        label = sample.path.with_suffix(".txt").name
        shutil.copyfile(sample.path,root/"images"/"val"/name)
        shutil.copyfile(args.data/"labels"/"train"/label,root/"labels"/"val"/label)
        records.append({**sample.row,"split":"val"})
    write_json(root/"manifest.json",records)
    config = args.output/"probe.yaml"
    write_json(config,{"path":str(root.resolve()),"train":"images/val","val":"images/val","nc":2,"names":CLASSES})
    model = LibreYOLO(str(args.weights.resolve()),device="cpu")
    common = {"data":str(config),"project":str(args.output),"name":"fit","epochs":args.epochs,"batch":4,
              "imgsz":256,"workers":0,"seed":10,"device":"cpu","amp":False,"optimizer":"sgd","lr0":.001,
              "warmup_epochs":4,"no_aug_epochs":0,"patience":args.epochs,"eval_interval":2,"save_period":10}
    fitting = model.train(**common,mosaic_prob=0.,mixup_prob=0.,hsv_prob=0.,flip_prob=0.)
    checkpoint = Path(fitting["best_checkpoint"])
    target = export(checkpoint,args.output/"best.onnx",256)
    result = compare(root,target,args.output/"overfit-score",256)
    write_json(args.output/"report.json",{"scope":"memorization only: training and evaluation shared four frames",
                "images":[r["name"] for r in records],"fit":common,"result":result,
                "epochs":[{"epoch":r["epoch"],"loss":r["train_loss"],"lr":r["lr"],"metrics":r["val_metrics"]}
                          for r in fitting["epoch_metrics"]]})


def model_arg(raw):
    label,sep,path=raw.partition("=")
    if not sep or not label.replace("-","").isalnum():
        raise argparse.ArgumentTypeError("Supply LABEL=PATH.")
    return label,Path(path)


def schedule(args):
    args.output.mkdir(parents=True,exist_ok=False)
    settings=SimpleNamespace(data=args.data,output=args.output/"fit",pretrained=args.weights,device="cpu",
                             size=320,epochs=8,batch=6,workers=0,cpu_threads=2,lr=.0025,seed=10,
                             mosaic=.25,mixup=0.,patience=4,save_period=10)
    train(settings,pretrained_release=RELEASES[args.architecture],training_options={"warmup_epochs":args.warmup})
    result=compare(args.data,settings.output/"equipment.onnx",args.output/"calculation",320)
    curves=read_json(settings.output/"metrics.json")
    verification=parity(args.data,Path(curves["best_checkpoint"]),settings.output/"equipment.onnx",320)
    write_json(args.output/"report.json",{"scope":"historical validation only","architecture":args.architecture,
                                         "warmup_epochs":args.warmup,
                                         "epochs":curves["epoch_metrics"],"result":result,
                                         "phase10_raw_parity":verification})


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    sub=cli.add_subparsers(dest="mode",required=True)
    for name in ("paired","overfit","schedule"):
        p=sub.add_parser(name)
        p.add_argument("data",type=Path)
        p.add_argument("output",type=Path)
        if name=="paired":
            p.add_argument("--model",type=model_arg,action="append",required=True)
            p.add_argument("--coco",type=Path)
        else:
            p.add_argument("--weights",type=Path,required=True)
            if name=="overfit":
                p.add_argument("--epochs",type=int,default=50)
            else:
                p.add_argument("--warmup",type=int,default=3,choices=range(0,5))
                p.add_argument("--architecture",choices=tuple(RELEASES),default="nano")
    args=cli.parse_args()
    if args.mode=="paired":
        import torch
        torch.set_num_threads(2)
        paired(args)
    elif args.mode=="overfit":
        overfit(args)
    else:
        schedule(args)


if __name__=="__main__":
    main()

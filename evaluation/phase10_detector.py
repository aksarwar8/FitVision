"""Train, compare and seal Phase 10 detector candidates without uploading test pixels."""
import argparse
from collections import Counter
from itertools import islice
from pathlib import Path
import shutil
from types import SimpleNamespace

import numpy as np

from fitvision.dataset_training.contracts import freeze_policy, verify_lock
from fitvision.equipment import DetectionConfig, YoloXDetector
from fitvision.equipment.calibration import calibrate
from fitvision.equipment.dataset import dataset_rows, samples
from fitvision.equipment.detector import preprocess
from fitvision.equipment.evaluation import evaluate
from fitvision.equipment.sources import file_digest, read_json, write_json
from fitvision.equipment.training import PRETRAINED_SHA256, PRETRAINED_URL, check_review, train

RELEASES = {
    "nano": (PRETRAINED_URL, PRETRAINED_SHA256, "LibreYOLOXn.pt"),
    "tiny": ("https://huggingface.co/LibreYOLO/LibreYOLOXt/resolve/8c91d58b18f70392c6a027dae056f61a76ddad0d/LibreYOLOXt.pt",
             "c8ec4707f96b6ec999db7ae799d520989045bf67eee86aafcccd33be58f7f28a", "LibreYOLOXt.pt"),
}
POLICY = Path("evaluation/results/phase10_promotion_policy.json")
HISTORICAL_PILOT = "a69dc484bbf50949e4c22b0c45d9b539e08e4a67a058d927fd7eb3974d84d397"


def development_copy(root, output, balanced, mining_model=None, mining_size=320):
    rows=dataset_rows(root)
    training=list(samples(root,rows,"train"))
    image_classes={r.path.name:{cls for cls,_ in r.labels} for r in training}
    frequencies=Counter(cls for labels in image_classes.values() for cls in labels)
    copies={}
    detector=(YoloXDetector(mining_model,mining_size,DetectionConfig(.15,.30),backend="ort",threads=2)
              if mining_model else None)
    for sample in training:
        name=sample.path.name
        counts=image_classes[name]
        repeats=max((min(3,round(max(frequencies.values())/frequencies[cls])) for cls in counts),default=1)
        if not balanced:
            repeats=1
        hard_negative=detector is not None and not counts and bool(detector.detect(sample.image))
        copies[name]={"copies":repeats+int(hard_negative),"hard_negative":hard_negative}
    for kind in ("images","labels"):
        shutil.copytree(root/kind/"val",output/kind/"val")
        dest=output/kind/"train"
        dest.mkdir(parents=True)
        for name,record in copies.items():
            original=Path(name) if kind=="images" else Path(name).with_suffix(".txt")
            source=root/kind/"train"/original
            for i in range(record["copies"]):
                target=dest/f"{original.stem}__sample{i}{original.suffix}"
                shutil.copyfile(source,target)
    return {"sampling":copies,"unique_train_images":len(training),
            "staged_train_entries":sum(r["copies"] for r in copies.values()),
            "mining_model_sha256":file_digest(mining_model) if mining_model else None}


def parity(root, checkpoint, exported, size):
    import torch
    from libreyolo import LibreYOLO
    model=LibreYOLO(str(checkpoint.resolve()),device="cpu").model.eval()
    model.head.export=True
    detector=YoloXDetector(exported,size,backend="ort",threads=2)
    parts=[]
    with torch.inference_mode():
        for row in islice(samples(root,dataset_rows(root),"val"),10):
            x,_=preprocess(row.image,size)
            delta=np.abs(model(torch.from_numpy(x)).numpy()-detector.forward(x))
            parts.append((float(delta[...,:4].max()),float(delta[...,4:].max())))
    pixels,scores=np.max(parts,axis=0)
    return {"validation_images":len(parts),"maximum_pixel_error":float(pixels),"maximum_score_error":float(scores),
            "passed":bool(pixels<.1 and scores<.0005)}


def experiment(args):
    plan=read_json(args.config)
    config=plan["arms"][args.arm]
    root=args.data
    if any((root/kind/"test").exists() for kind in ("images","labels")):
        raise ValueError("Use the stage-training output with no test media or annotations.")
    check_review(root,root/"stats.json",root/"review.json")
    args.output.mkdir(parents=True,exist_ok=False)
    balanced=bool(config.get("balanced"))
    use_mining=bool(config.get("hard_negatives"))
    if use_mining != bool(args.mining_model):
        raise ValueError("This arm requires its frozen development-only mining detector.")
    staged=args.output/"resampled" if balanced or use_mining else None
    audit=development_copy(root,staged,balanced,args.mining_model,args.mining_size) if staged else None
    defaults=dict(plan["common"],**config)
    settings=SimpleNamespace(**{key:val for key,val in defaults.items()
                               if key not in ("architecture","balanced","hard_negatives","mosaic_scale","min_lr_ratio")},
                             output=args.output/"fit",data=root,pretrained=args.pretrained,device=args.device)
    options={key:defaults[key] for key in ("mosaic_scale","min_lr_ratio") if key in defaults}
    train(settings,pretrained_release=RELEASES[config["architecture"]],training_root=staged,training_options=options)
    fit=settings.output
    model=fit/"equipment.onnx"
    checkpoint=Path(read_json(fit/"metrics.json")["best_checkpoint"])
    validation=evaluate(root,model,args.output/"validation",split="val",size=settings.size,
                        backend="ort",threads=2,confidence=.15,nms=.45,object_sizes=True)
    write_json(args.output/"experiment.json",{"arm":args.arm,"preregistered_config_sha256":file_digest(args.config),
                "dataset_sha256":file_digest(root/"manifest.json"),"export_sha256":file_digest(model),
                "input_size":settings.size,
                "validation_metrics_sha256":file_digest(args.output/"validation"/"metrics.json"),
                "validation_ap":validation["map50_95"],"parity":parity(root,checkpoint,model,settings.size),
                "sampling":audit,"scope":"validation; fixed operating point before separate calibration"})


def disjoint_calibration(dataset, calibration):
    main=dataset_rows(dataset)
    other=dataset_rows(calibration)
    if any(x["split"]!="val" for x in other):
        raise ValueError("A separate calibration root must contain only val-directory calibration records.")
    for key in ("group","source_id","video_sha256","image_sha256"):
        if {r[key] for r in main}&{r[key] for r in other}:
            raise ValueError(f"Calibration overlaps the development/test dataset by {key}.")


def seal(args):
    manifest=file_digest(args.data/"manifest.json")
    if manifest==HISTORICAL_PILOT:
        raise ValueError("The previously scored detector pilot is a historical cohort.")
    disjoint_calibration(args.data,args.calibration)
    validation=read_json(args.validation)
    if (validation["export_sha256"]!=file_digest(args.model)
            or validation["dataset_sha256"]!=manifest
            or validation["input_size"]!=args.size
            or not validation["parity"]["passed"]
            or not validation["validation_ap"]>0):
        raise ValueError("Calibration requires the validation-selected export, positive validation AP and passing parity.")
    args.output.mkdir(parents=True,exist_ok=False)
    selection=args.output/"calibration.json"
    result=calibrate(args.calibration,args.model,selection,size=args.size,backend="ort",threads=2)
    artifacts={str(path):file_digest(path) for path in (args.model,selection,args.validation)}
    freeze_policy(args.output/"frozen.json",dataset={"test_manifest":manifest,
                  "calibration_manifest":file_digest(args.calibration/"manifest.json")},policy=POLICY,
                  selection={"parameters":result["chosen"],"size":args.size},artifacts=artifacts)


def final_test(args):
    saved=read_json(args.seal/"frozen.json")
    manifest=file_digest(args.data/"manifest.json")
    if (args.seal/"opened.json").exists() or saved["dataset"]["test_manifest"]!=manifest:
        raise ValueError("Sealed test manifest changed or has already been opened for this lock.")
    lock=verify_lock(args.seal/"frozen.json",saved["dataset"],POLICY,
                     artifact_paths=[str(args.model),str(args.seal/"calibration.json"),str(args.validation)])
    write_json(args.seal/"opened.json",{"lock_sha256":file_digest(args.seal/"frozen.json")})
    settings=lock["selection"]["parameters"]
    evaluate(args.data,args.model,args.output,split="test",size=lock["selection"]["size"],
             backend="ort",threads=2,confidence=settings["confidence"],nms=settings["nms"],object_sizes=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    arm=sub.add_parser("train")
    arm.add_argument("config",type=Path)
    arm.add_argument("arm")
    arm.add_argument("data",type=Path)
    arm.add_argument("output",type=Path)
    arm.add_argument("--device",choices=("0","cpu"),default="0")
    arm.add_argument("--pretrained",type=Path)
    arm.add_argument("--mining-model",type=Path)
    arm.add_argument("--mining-size",type=int,default=320)
    calibrate_cmd=sub.add_parser("freeze")
    for key in ("data","calibration","model","output"):
        calibrate_cmd.add_argument(key,type=Path)
    calibrate_cmd.add_argument("--size",type=int,required=True)
    calibrate_cmd.add_argument("--validation",type=Path,required=True)
    test=sub.add_parser("test")
    for key in ("data","model","seal","output"):
        test.add_argument(key,type=Path)
    test.add_argument("--validation",type=Path,required=True)
    args=parser.parse_args()
    {"train":experiment,"freeze":seal,"test":final_test}[args.command](args)


if __name__=="__main__":
    main()

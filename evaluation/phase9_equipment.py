"""Tiling and paired equipment corruptions on historical validation media only."""

import argparse
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from fitvision.equipment import CLASSES, DetectionConfig, YoloXDetector
from fitvision.equipment.dataset import dataset_rows, samples
from fitvision.equipment.evaluation import coco_ap, match_errors
from fitvision.equipment.calibration import class_counts
from fitvision.equipment.sources import file_digest, read_json, write_json
from fitvision.research.corruptions import Corruption, conditions
from fitvision.research.detection import tiled_detect, transform_box


def evaluate(rows,detector,corruption,*, tiled=False):
    images,truth_boxes,predictions,hard,latency=[],[],[],[],[]
    for image_id,sample in enumerate(rows,1):
        image,matrix=corruption.apply(sample.image)
        h,w=image.shape[:2]
        images.append({"id":image_id,"width":w,"height":h})
        truth=tuple((i,new) for i,box in sample.labels if (new:=transform_box(box,matrix,w,h)) is not None)
        for i,box in truth:
            x,y,bw,bh=box.xywh
            truth_boxes.append({"id":len(truth_boxes)+1,"image_id":image_id,"category_id":i,
                                "bbox":[x,y,bw,bh],"area":bw*bh,"iscrowd":0})
        start=perf_counter_ns()
        boxes=tiled_detect(image,detector.detect,nms_iou=.45) if tiled else detector.detect(image)
        latency.append((perf_counter_ns()-start)/1e6)
        for prediction in boxes:
            predictions.append({"image_id":image_id,"category_id":prediction.class_id,
                                "bbox":list(prediction.box.xywh),"score":prediction.confidence})
        hard.append((sample.path.name,truth,boxes,max(w,h)))
    return {**coco_ap(images,truth_boxes,predictions),"cpu_p50_ms":float(np.median(latency)),
            "cpu_p95_ms":float(np.percentile(latency,95)),"images":len(images),"boxes":len(truth_boxes)},hard


def operating(samples, input_size, frozen=None):
    def score(threshold):
        totals=np.zeros((len(CLASSES),3),int)
        failures=[]
        scale={"small":{"match":0,"miss":0},"other":{"match":0,"miss":0}}
        for name,truth,boxes,long_edge in samples:
            boxes=tuple(box for box in boxes if box.confidence>=threshold)
            totals+=np.asarray(class_counts(truth,boxes))
            pairs,missed,false=match_errors(truth,boxes,.5)
            for i,_,box in ((j,c,b) for j,(c,b) in enumerate(truth)):
                projected_area=box.xywh[2]*box.xywh[3]*(input_size/long_edge)**2
                key="small" if projected_area<32**2 else "other"
                correct=any(pair[0]==i and boxes[pair[1]].class_id==truth[i][0] for pair in pairs)
                scale[key]["match" if correct else "miss"]+=1
            wrong=sum(truth[i][0]!=boxes[j].class_id for i,j in pairs)
            if missed or false or wrong:
                failures.append({"image":name,"misses":len(missed),"false_positives":len(false),"wrong_class":wrong})
        tp,fp,fn=totals.T
        precision=float(tp.sum()/max(1,(tp+fp).sum()))
        recall=float(tp.sum()/max(1,(tp+fn).sum()))
        f1=float(np.mean(2*tp/np.maximum(1,2*tp+fp+fn)))
        return {"confidence":threshold,"precision":precision,"recall":recall,"macro_f1":f1,
                "classified":totals.tolist(),"scale":scale,"failure_examples":failures}
    if frozen is not None:
        return score(frozen)
    return max((score(t) for t in (.02,.05,.10,.15,.25,.40,.60)),key=lambda r:(r["macro_f1"],r["confidence"]))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    parser.add_argument("model",type=Path)
    parser.add_argument("selection",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    settings=read_json(args.selection)
    if settings["split"]!="val" or settings["model_sha256"]!=file_digest(args.model):
        raise ValueError("Expected the frozen V2 validation operating point.")
    if settings["manifest_sha256"]!=file_digest(args.data/"manifest.json"):
        raise ValueError("The equipment corpus changed.")
    manifest=dataset_rows(args.data)
    validation=list(samples(args.data,manifest,"val"))
    size=settings["input_size"]
    def detector(nms):
        return YoloXDetector(args.model,settings["input_size"],DetectionConfig(.001,nms),
                             backend=settings["backend"],threads=settings["threads"])
    baseline=detector(settings["chosen"]["nms"])
    baseline.detect(validation[0].image)
    curves={}
    for condition in conditions():
        stats,pred=evaluate(validation,baseline,condition)
        curves[f"{condition.name}-{condition.severity}"]={**stats,"operating":operating(pred,size,settings["chosen"]["confidence"])}
    tiling={}
    for nms_iou in (.30,.45,.60):
        stats,pred=evaluate(validation,detector(nms_iou),Corruption(),tiled=True)
        tiling[str(nms_iou)]={**stats,"operating":operating(pred,size)}
    winner=max(tiling,key=lambda k:tiling[k]["operating"]["macro_f1"])
    hard=[]
    for sample in samples(args.data,manifest,"train"):
        if sample.labels:
            continue
        predictions=tuple(d for d in baseline.detect(sample.image) if d.confidence>=settings["chosen"]["confidence"])
        if predictions:
            hard.append({"image":sample.path.name,"group":sample.row["group"],"false_positives":len(predictions)})
    write_json(args.output,{"evidence":"historical development validation and paired synthetic impairments","split":"val",
                            "model_sha256":settings["model_sha256"],"dataset_sha256":settings["manifest_sha256"],
                            "corruptions":curves,"clean_tiling_local_nms":tiling,"validation_selected_tiling_nms":winner,
                            "tile_merge_nms":.45,"tile_overlap":.30,"small_definition":"area < 32^2 in full-frame model coordinates",
                            "training_hard_negative_candidates":hard})


if __name__=="__main__":
    main()

"""Fixed-model comparison on independently attributed COCO person masks."""

import argparse
from pathlib import Path
from statistics import mean
from time import perf_counter_ns

import cv2
import numpy as np

from fitvision.dataset_training.contracts import canonical_digest, freeze_policy, verify_lock
from fitvision.equipment.sources import file_digest, read_json, write_json
from fitvision.research.statistics import paired_bootstrap
from fitvision.segmentation import foreground_from_scores, mask_overlap

POLICY = Path("evaluation/results/phase10_promotion_policy.json")
THRESHOLD = .5
MODEL_IDS = {
    "landscape": ("models/selfie_segmenter_landscape.tflite", "490e9ea734313e0de10fa0cd9e3c6133e36ea4db2b7a49bde9ef019f72796b8e"),
    "general": ("artifacts/phase10/selfie-general.tflite", "191ac9529ae506ee0beefa6b2c945a172dab9d07d1e802a290a4e4038226658b"),
    "multiclass": ("artifacts/phase10/selfie-multiclass.tflite", "c6748b1253a99067ef71f7e26ca71096cd449baefa8f101900ea23016507e0e0"),
}


def boundary_f1(prediction, target, radius):
    if prediction.shape != target.shape or prediction.ndim != 2 or radius < 1:
        raise ValueError("Boundary scoring needs matching masks and positive tolerance.")
    def contour(mask):
        mask = mask.astype(np.uint8)
        core = cv2.erode(mask, np.ones((3,3),np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)
        return (mask > 0) & (core == 0)
    a,b = contour(prediction),contour(target)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*radius+1,2*radius+1))
    near_a = cv2.dilate(a.astype(np.uint8),kernel)>0
    near_b = cv2.dilate(b.astype(np.uint8),kernel)>0
    precision = (a & near_b).sum()/max(1,a.sum())
    recall = (b & near_a).sum()/max(1,b.sum())
    return float(2*precision*recall/(precision+recall)) if precision+recall else 0.


def plane(scores, labels):
    values = [np.asarray(x).squeeze() for x in scores]
    names = [x.lower() for x in labels]
    if names == ["selfie"] and len(values) == 1:
        return values[0]
    if names == ["background", "person"] and len(values) == 2:
        return values[1]
    if names == ["background", "hair", "body-skin", "face-skin", "clothes", "others"] and len(values) == 6:
        # COCO persons exclude personal accessories as a separate segmentation category.
        return np.sum(values[1:5],axis=0)
    raise ValueError(f"Unexpected model schema: {names}")


def detect(task, mp, bgr):
    rgb = cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
    result = task.segment(mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb))
    values = [mask.numpy_view() for mask in result.confidence_masks]
    return foreground_from_scores(plane(values,task.labels),rgb.shape[1],rgb.shape[0],THRESHOLD).mask


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--policy",type=Path,default=POLICY)
    args=parser.parse_args()
    import mediapipe as mp
    cv2.setNumThreads(2)
    references=read_json(args.manifest)
    if len({r["group"] for r in references}) != len(references) or any(r["split"]!="test" for r in references):
        raise ValueError("Use a distinct-photographer test cohort.")
    dataset={"manifest_sha256":file_digest(args.manifest),"photos":len(references)}
    artifacts={name:digest for name,digest in MODEL_IDS.values()}
    lock=args.output.with_suffix(".lock.json")
    parameters={"threshold":THRESHOLD,"mode":"IMAGE","multiclass_channels":[1,2,3,4],
                "boundary_radius_fraction_of_diagonal":.0075}
    if not lock.exists():
        freeze_policy(lock,dataset=dataset,policy=args.policy,selection=parameters,artifacts=artifacts)
    saved=verify_lock(lock,dataset,args.policy)
    if saved["selection"] != parameters:
        raise ValueError("Mask inference rules differ from the frozen policy.")
    results={}
    for name,(path,_) in MODEL_IDS.items():
        vision=mp.tasks.vision
        options=vision.ImageSegmenterOptions(base_options=mp.tasks.BaseOptions(
            model_asset_path=path,delegate=mp.tasks.BaseOptions.Delegate.CPU),
            running_mode=vision.RunningMode.IMAGE,output_confidence_masks=True,output_category_mask=False)
        rows=[]
        with vision.ImageSegmenter.create_from_options(options) as segmenter:
            for i,ref in enumerate(references):
                image_path, mask_path = [args.manifest.parent/ref[key] for key in ("image","mask")]
                if file_digest(image_path)!=ref["image_sha256"] or file_digest(mask_path)!=ref["mask_sha256"]:
                    raise ValueError("Reference pixels changed after selection.")
                image=cv2.imread(str(image_path))
                truth=cv2.imread(str(mask_path),cv2.IMREAD_GRAYSCALE)>0
                h,w=truth.shape
                if i==0:
                    for _ in range(3):
                        detect(segmenter,mp,image)
                radius=max(1,round(.0075*np.hypot(h,w)))
                start=perf_counter_ns()
                prediction=detect(segmenter,mp,image)
                latency=(perf_counter_ns()-start)/1e6
                occluded=image.copy()
                patch=(slice(int(.35*h),int(.65*h)),slice(int(.32*w),int(.68*w)))
                occluded[patch]=40
                visible=truth.copy()
                visible[patch]=False
                damaged=detect(segmenter,mp,occluded)
                # Evaluate surviving foreground outside the artificial patch.
                damaged[patch]=False
                rows.append({"coco_id":ref["coco_id"],"group":ref["group"],"elapsed_ms":latency,
                             **mask_overlap(prediction,truth),"boundary_f1":boundary_f1(prediction,truth,radius),
                             "occluded_visible_iou":mask_overlap(damaged,visible)["iou"],
                             "occlusion_preserved_truth_fraction":float(visible.sum()/truth.sum())})
        results[name]={"rows":rows,"photos":len(rows),"mean_iou":mean(r["iou"] for r in rows),
                       "mean_dice":mean(r["dice"] for r in rows),"boundary_f1":mean(r["boundary_f1"] for r in rows),
                       "occlusion_mean_visible_iou":mean(r["occluded_visible_iou"] for r in rows if r["occluded_visible_iou"] is not None),
                       "p50_ms":float(np.median([r["elapsed_ms"] for r in rows])),
                       "p95_ms":float(np.percentile([r["elapsed_ms"] for r in rows],95))}
    base=np.array([r["iou"] for r in results["landscape"]["rows"]])
    for model,result in results.items():
        delta=np.array([r["iou"] for r in result["rows"]])-base
        result["paired_iou_change_vs_landscape"]=paired_bootstrap([r["group"] for r in result["rows"]],
                                                                 lambda i: delta[i].mean(),draws=1000)
    write_json(args.output,{"version":canonical_digest(references),"lock_sha256":file_digest(lock),"models":results,
                            "notes":"Frozen still-image inference. Synthetic occlusion is assessed outside the covered patch."})


if __name__=="__main__":
    main()

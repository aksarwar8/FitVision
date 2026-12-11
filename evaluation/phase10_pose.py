"""Measure visible-joint PCK and torso viewpoint against independent COCO references."""
import argparse
from collections import defaultdict
from contextlib import ExitStack
import json
from pathlib import Path
from time import perf_counter_ns
from zipfile import ZipFile

import cv2
import numpy as np
from sklearn.metrics import confusion_matrix, f1_score

from fitvision.equipment import Box
from fitvision.equipment.sources import file_digest, read_json, write_json
from fitvision.movement_geometry import point_confidence, viewpoint, visible_points
from fitvision.movenet import COCO_TO_BLAZE, MOVENET_SHA256, MoveNetPoseEstimator
from fitvision.multi_pose import MediaPipeMultiPoseEstimator, person_geometry
from fitvision.pose import PoseConfig, PoseResult
from fitvision.research.statistics import paired_bootstrap
from fitvision.research.viewpoints import VIEWS, classify, evidence
from fitvision.tracking import assign
from fitvision.video import VideoFrame


def reference_box(annotation):
    x, y, w, h = annotation["bbox"]
    return Box(x, y, x + w, y + h)


def count_points(reference, pose, width, height, threshold=.20):
    tolerance = threshold * np.sqrt(reference["bbox"][2] * reference["bbox"][3])
    available = {p.index: p for p in visible_points_dict(pose, width, height)}
    n = emitted = correct = 0
    for i, (x, y, visibility) in zip(COCO_TO_BLAZE, np.reshape(reference["keypoints"], (17, 3)), strict=True):
        if visibility != 2:
            continue
        n += 1
        if i in available:
            p = available[i]
            emitted += 1
            correct += np.hypot(p.x * width - x, p.y * height - y) <= tolerance
    return n, int(emitted), int(correct)


def visible_points_dict(pose, width, height):
    return (p for p in pose.landmarks if point_confidence(p) >= .25 and 0 <= p.x <= 1 and 0 <= p.y <= 1)


def collect(estimator, multi, images, refs, manifest, manual):
    rows = []
    for index, asset in enumerate(manifest):
        identity = asset["coco_id"]
        image_path = images/asset["image"]
        if file_digest(image_path) != asset["image_sha256"]:
            raise ValueError("Frozen COCO image changed.")
        rgb = cv2.imread(str(image_path))
        h, w = rgb.shape[:2]
        frame = VideoFrame(index, index*100, rgb)
        infer = (lambda: estimator.estimate_people(frame)[0]) if multi else (lambda: (estimator.estimate(frame),))
        if index == 0:
            for _ in range(3):
                infer()
        start = perf_counter_ns()
        poses = infer()
        latency = (perf_counter_ns() - start) / 1e6
        valid = [(p, shape[0]) for p in poses if (shape := person_geometry(p, w, h))]
        truth = refs[identity]
        weights = np.array([[reference_box(ref).iou(box) for _, box in valid] for ref in truth])
        matches = {i: valid[j][0] for i, j in assign(weights, .30)}
        parts = [count_points(ref, matches.get(i, PoseResult((), 0)), w, h) for i, ref in enumerate(truth)]
        counts = [int(sum(column)) for column in zip(*parts, strict=True)]
        row = {"image_id": identity, "source": asset["group"], "people": len(truth), "matched": len(matches),
               "visible": counts[0], "emitted": counts[1], "correct": counts[2], "latency_ms": latency}
        if multi:
            review = manual[str(identity)]
            target = next((i for i, ref in enumerate(truth) if ref["id"] == review["annotation_id"]), None)
            if target is None:
                raise ValueError("Manual viewpoint reference does not name a COCO person.")
            pose = matches.get(target, PoseResult((), 0))
            baseline = viewpoint(visible_points(pose.landmarks, w, h, .53))
            row["viewpoint"] = {"label": review["label"], "phase8_ratio": (baseline.label, baseline.confidence),
                                "phase9_2d": classify(*evidence(pose, w, h)),
                                "phase9_3d": classify(*evidence(pose, w, h, world=True))}
        rows.append(row)
    return rows


def summarize_pose(rows):
    parts = {key:sum(r[key] for r in rows) for key in ("people", "matched", "visible", "emitted", "correct")}
    return {**parts, "coverage": parts["emitted"]/parts["visible"], "pck20": parts["correct"]/parts["visible"],
            "p50_ms": float(np.median([r["latency_ms"] for r in rows])),
            "p95_ms": float(np.percentile([r["latency_ms"] for r in rows], 95)), "rows": rows}


def views(rows):
    labels = np.array([r["viewpoint"]["label"] for r in rows])
    groups = [r["source"] for r in rows]
    reports = {}
    for arm in ("phase8_ratio", "phase9_2d", "phase9_3d"):
        chosen = np.array([r["viewpoint"][arm][0] for r in rows])
        conf = np.array([r["viewpoint"][arm][1] for r in rows])
        reports[arm] = {"accuracy":float(np.mean(chosen==labels)),
                        "macro_f1":float(f1_score(labels,chosen,labels=VIEWS,average="macro",zero_division=0)),
                        "confusion_rows_truth":confusion_matrix(labels,chosen,labels=VIEWS).tolist(),
                        "accuracy_grouped_ci":paired_bootstrap(groups,lambda i:np.mean(chosen[i]==labels[i]),draws=1000),
                        "selective_curve":[{"minimum_confidence":t,"coverage":float(mask.mean()),
                          "accuracy":float((chosen[mask]==labels[mask]).mean()) if mask.any() else None}
                          for t in (.0,.4,.6,.8) for mask in [(conf>=t)&(chosen!="unknown")]]}
    return {"labels":list(VIEWS),"support":{label:int((labels==label).sum()) for label in VIEWS},"models":reports}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("archive","manifest","viewpoint_review","output"):
        parser.add_argument(key,type=Path)
    parser.add_argument("--pose",type=Path,default=Path("models/pose_landmarker_lite.task"))
    parser.add_argument("--movenet",type=Path,default=Path("models/movenet-lightning-fp16.tflite"))
    args=parser.parse_args()
    cv2.setNumThreads(2)
    manifest=read_json(args.manifest)
    manual=read_json(args.viewpoint_review)
    if file_digest(args.movenet)!=MOVENET_SHA256:
        raise ValueError("MoveNet must match the pinned release.")
    groups = {r["coco_id"] for r in manifest}
    with ZipFile(args.archive) as archive:
        labels=json.loads(archive.read("annotations/person_keypoints_val2017.json"))
    refs=defaultdict(list)
    for row in labels["annotations"]:
        if row["image_id"] in groups and row["num_keypoints"] and not row["iscrowd"]:
            refs[row["image_id"]].append(row)
    arms={}
    with ExitStack() as opened:
        media=opened.enter_context(MediaPipeMultiPoseEstimator(PoseConfig(args.pose),include_world=True))
        move=opened.enter_context(MoveNetPoseEstimator(args.movenet))
        for name,est,multi in (("mediapipe_multi",media,True),("movenet_single",move,False)):
            arms[name]=summarize_pose(collect(est,multi,args.manifest.parent,refs,manifest,manual))
    write_json(args.output,{"photo_groups":len(groups),"keypoint_archive_sha256":file_digest(args.archive),
                           "view_labels_sha256":file_digest(args.viewpoint_review),"pose":arms,
                           "viewpoint":views(arms["mediapipe_multi"]["rows"]),
                           "scope":"Sports stills. Pose PCK20 scores all visible reference joints, including unmatched people."})


if __name__=="__main__":
    main()

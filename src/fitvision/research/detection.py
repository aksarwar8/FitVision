"""ROI detection helpers shared by Phase 9 research experiments."""

from dataclasses import replace

import numpy as np

from fitvision.equipment import Box, Detection


def nms(predictions, threshold=.45):
    if not 0 < threshold <= 1:
        raise ValueError("NMS IoU must be positive and at most one.")
    kept=[]
    for candidate in sorted(predictions,key=lambda d:-d.confidence):
        if all(candidate.class_id!=p.class_id or candidate.box.iou(p.box)<threshold for p in kept):
            kept.append(candidate)
    return tuple(kept)


def grid_regions(width,height,overlap=.30):
    if min(width,height)<2 or not 0 <= overlap < 1:
        raise ValueError("Tiling requires an image and a valid overlap fraction.")
    w=max(1,round(width*(1+overlap)/2))
    h=max(1,round(height*(1+overlap)/2))
    return [(x,y,x+w,y+h) for x in (0,width-w) for y in (0,height-h)]


def tiled_detect(image, detect, *, overlap=.30, nms_iou=.45, retain_full=True):
    h,w=image.shape[:2]
    results=list(detect(image)) if retain_full else []
    for x1,y1,x2,y2 in grid_regions(w,h,overlap):
        for item in detect(image[y1:y2,x1:x2]):
            a,b,c,d=item.box.xyxy
            results.append(replace(item,box=Box(a+x1,b+y1,c+x1,d+y1)))
    return nms(results,nms_iou)


def transform_box(box, matrix, width,height):
    x1,y1,x2,y2=box.xyxy
    points=np.array([[x1,y1,1.],[x2,y1,1.],[x1,y2,1.],[x2,y2,1.]])@matrix.T
    a,b=np.clip(points.min(0),0,[width,height])
    c,d=np.clip(points.max(0),0,[width,height])
    return Box(a,b,c,d) if c>a and d>b else None

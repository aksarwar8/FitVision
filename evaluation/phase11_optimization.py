"""CPU trade-offs on the historical V2 detector and a real 70-frame pose diagnostic."""
import argparse
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from queue import Full, Queue
from threading import Event, Thread
from time import perf_counter_ns

import cv2
import numpy as np

from fitvision.equipment import DetectionConfig, YoloXDetector
from fitvision.equipment.dataset import dataset_rows, samples
from fitvision.equipment.detector import preprocess
from fitvision.equipment.evaluation import evaluate
from fitvision.equipment.sources import file_digest, write_json
from fitvision.exercises import PROFILES
from fitvision.features import FeatureExtractor
from fitvision.pipeline import RunMetrics, process_stream
from fitvision.pose import MediaPipePoseEstimator, PoseConfig
from fitvision.repetitions import RepCounter
from fitvision.video import OpenCVSource


def ms(tick):
    return (perf_counter_ns()-tick)/1e6


def percentiles(samples_ms):
    return {"p50_ms":float(np.median(samples_ms)),"p95_ms":float(np.percentile(samples_ms,95))}


def signature(items):
    return [(d.class_id,list(d.box.xyxy),d.confidence) for d in items]


def equivalent(a,b):
    return len(a)==len(b) and all(x[0]==y[0] and np.allclose(x[1],y[1],rtol=1e-5,atol=.01)
                                  and abs(x[2]-y[2])<.0001 for x,y in zip(a,b,strict=True))


def ort_threads(model, pictures):
    answers={}
    anchor=None
    for threads in (1,2,4):
        tick=perf_counter_ns()
        detector=YoloXDetector(model,320,DetectionConfig(.15,.45),backend="ort",threads=threads)
        load=ms(tick)
        for img in pictures[:3]:
            detector.detect(img)
        durations,tensors,records=[],[],[]
        for img in pictures:
            tick=perf_counter_ns()
            records.append(signature(detector.detect(img)))
            durations.append(ms(tick))
            tensor,_=preprocess(img,320)
            tick=perf_counter_ns()
            detector.forward(tensor)
            tensors.append(ms(tick))
        # Reuse preprocessing for repeated-input runtime-only measurement; image identity is unchanged.
        if anchor is None:
            anchor=records
        answers[str(threads)]={"warm_detect":percentiles(durations),"tensor_already_ready":percentiles(tensors),
                               "initialization_ms":load,"matches_threads_1":all(
                                   equivalent(a,b) for a,b in zip(anchor,records,strict=True))}
    cold=[]
    for _ in range(3):
        tick=perf_counter_ns()
        YoloXDetector(model,320,DetectionConfig(.15,.45),backend="ort",threads=2).detect(pictures[0])
        cold.append(ms(tick))
    return {"threads":answers,"cold_init_plus_detect":percentiles(cold)}


def detection_intervals(model,pictures):
    detector=YoloXDetector(model,320,DetectionConfig(.15,.45),backend="ort",threads=2)
    truth=[detector.detect(img) for img in pictures]
    gray=[cv2.resize(cv2.cvtColor(img,cv2.COLOR_BGR2GRAY),(64,36)) for img in pictures]
    report={}
    for method in ("every-frame","every-three","adaptive"):
        kept=None
        calls=pairs=ref_count=proposals=0
        age=0
        tick=perf_counter_ns()
        for i,img in enumerate(pictures):
            changed=float(np.mean(cv2.absdiff(gray[i],gray[i-1]))) if i else 0.
            if (kept is None or method=="every-frame" or
                method=="every-three" and i%3==0 or
                method=="adaptive" and (changed>3.0 or age>=3)):
                kept=detector.detect(img)
                calls+=1
                age=0
            else:
                age+=1
            unmatched=set(range(len(kept)))
            for ref in truth[i]:
                candidates=[(ref.box.iou(kept[j].box),j) for j in unmatched if kept[j].class_id==ref.class_id]
                if candidates:
                    best,j=max(candidates)
                    if best>=.5:
                        pairs+=1
                        unmatched.remove(j)
            ref_count+=len(truth[i])
            proposals+=len(kept)
        report[method]={"detector_calls":calls,"agreement_recall_iou50":pairs/ref_count if ref_count else None,
                        "agreement_precision_iou50":pairs/proposals if proposals else None,"loop_ms":ms(tick)}
    return {"scope":"Agreement with every-frame detections. Proxy stale boxes, no ground-truth accuracy.", "arms":report}


@contextmanager
def decode(video, buffered):
    if not buffered:
        with OpenCVSource(video) as source:
            yield source.frames()
        return
    queue=Queue(maxsize=2)
    stop=Event()
    def put(value):
        while not stop.is_set():
            try:
                queue.put(value,timeout=.05)
                return
            except Full:
                continue
    def run():
        try:
            with OpenCVSource(video) as source:
                for frame in source.frames():
                    if stop.is_set():
                        return
                    put(frame)
        except Exception as error:
            put(error)
        finally:
            put(None)
    thread=Thread(target=run,daemon=True)
    thread.start()
    def each():
        while (item:=queue.get()) is not None:
            if isinstance(item,Exception):
                raise item
            yield item
    try:
        yield each()
    finally:
        stop.set()
        thread.join(timeout=3)


def pose_sampling(video, pose):
    report={}
    for name,step,buffered in (("direct",1,False),("stride-2",2,False),("stride-3",3,False),("queued-2",1,True)):
        counter,metric=RepCounter(PROFILES["squat"]),RunMetrics()
        events=[]
        tick=perf_counter_ns()
        with decode(video,buffered) as frames,MediaPipePoseEstimator(PoseConfig(pose)) as estimator:
            init=ms(tick)
            process_stream((f for f in frames if f.index%step==0),estimator,lambda *_:True,metric,
                           rep_counter=counter,feature_extractor=FeatureExtractor(),consume_rep=events.append)
        report[name]={"frames":metric.frames,"frames_with_pose":metric.frames_with_pose,"frame_loop_fps":metric.processing_fps,
                      "open_and_model_ms":init,"elapsed_with_model_ms":ms(tick),"repetitions":[asdict(r) for r in events]}
    return report


def precision_runs(model,root,output):
    import onnx
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
    from onnxruntime.transformers.float16 import convert_float_to_float16

    class Reader(CalibrationDataReader):
        def __init__(self):
            name=onnx.load(model).graph.input[0].name
            training=samples(root,dataset_rows(root),"train")
            self.items=iter({name:preprocess(r.image,320)[0]} for _,r in zip(range(8),training))
        def get_next(self):
            return next(self.items,None)

    def fp16(path):
        onnx.save(convert_float_to_float16(onnx.load(model),keep_io_types=True),path)

    def int8(path):
        quantize_static(model,path,Reader(),quant_format=QuantFormat.QDQ,activation_type=QuantType.QUInt8,
                        weight_type=QuantType.QInt8,op_types_to_quantize=["Conv"])

    result={}
    for label,fn in (("fp32",None),("fp16",fp16),("int8-qdq-train8",int8)):
        file=output/f"{label}.onnx" if fn else model
        try:
            if fn:
                fn(file)
            report=evaluate(root,file,output/label,split="val",backend="ort",size=320,threads=2,
                            confidence=.15,nms=.45,previews=0)
            result[label]={k:report[k] for k in ("map50","map50_95","operating_micro","cpu")}
            result[label]["bytes"]=file.stat().st_size
        except (RuntimeError,ValueError,TypeError,OSError) as error:
            result[label]={"error":str(error),"type":type(error).__name__}
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("video","model","dataset","output"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--pose",type=Path,default=Path("models/pose_landmarker_lite.task"))
    parser.add_argument("--interval-video",type=Path)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    cv2.setNumThreads(2)
    with OpenCVSource(args.video) as decoder:
        from itertools import islice

        pictures=[frame.bgr for frame in islice(decoder.frames(),24)]
    report={"video_sha256":file_digest(args.video),"model_sha256":file_digest(args.model),
            "ort":ort_threads(args.model,pictures),"pose_sampling":pose_sampling(args.video,args.pose)}
    if args.interval_video:
        with OpenCVSource(args.interval_video) as decoder:
            selected=[frame.bgr for frame in islice(decoder.frames(),32)]
        report["detector_intervals"]=detection_intervals(args.model,selected)
        report["detector_interval_video_sha256"]=file_digest(args.interval_video)
    report["precision"]=precision_runs(args.model,args.dataset,args.output)
    write_json(args.output/"report.json",report)


if __name__=="__main__":
    main()

"""Export a reproducible untrained two-class YOLOX graph for runtime tests."""

import argparse
from pathlib import Path

import numpy as np
import torch
from libreyolo import LibreYOLO

from fitvision.equipment import CLASSES, YoloXDetector
from fitvision.equipment.detector import preprocess, validate_size
from fitvision.equipment.sources import file_digest
from fitvision.equipment.training import PRETRAINED_SHA256
from fitvision.video import OpenCVSource


def check_numerics(saved: Path, network, video: Path, size: int):
    adapters = {name: YoloXDetector(saved, size, backend=name) for name in ("opencv", "ort")}
    errors = {name: np.zeros(2) for name in adapters}
    network.eval()
    network.head.export = True
    try:
        with torch.inference_mode(), OpenCVSource(video) as source:
            count = 0
            for frame in source.frames():
                tensor, _ = preprocess(frame.bgr, size)
                reference = network(torch.from_numpy(tensor)).numpy()
                for name, adapter in adapters.items():
                    delta = np.abs(adapter.forward(tensor) - reference)
                    pair = (delta[..., :4].max(), delta[..., 4:].max())
                    errors[name] = np.maximum(errors[name], pair)
                count += 1
                if count == 10:
                    break
        for name, (pixels, probability) in errors.items():
            print(f"{name} {size}px, {count} frames vs PyTorch: max {pixels:.6f}px and {probability:.7f} probability")
            if pixels >= .1 or probability >= .0005:
                raise ValueError("ONNX runtime parity exceeded the fixture tolerance.")
    finally:
        network.head.export = False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--sizes", type=int, nargs="+", default=[320, 416])
    parser.add_argument("--check-video", type=Path, help="Compare PyTorch, OpenCV and ONNX Runtime on 10 frames")
    args = parser.parse_args()
    if file_digest(args.checkpoint) != PRETRAINED_SHA256:
        parser.error("Provide the documented Apache-2.0 LibreYOLOXn.pt checkpoint.")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(7)
    torch.set_num_threads(2)
    model = LibreYOLO(str(args.checkpoint.resolve()), device="cpu")
    # This is the pinned backend's two-class head rebuild. The new class weights
    # are random and serve only to exercise the deployment shape.
    model._rebuild_for_new_classes(len(CLASSES))
    model.names = dict(enumerate(CLASSES))
    for size in args.sizes:
        validate_size(size)
        destination = args.output.resolve() / f"fixture-{size}.onnx"
        model.export(format="onnx", output_path=str(destination),
                     imgsz=size, batch=1, dynamic=False, simplify=False, opset=13, device="cpu")
        if args.check_video is not None:
            check_numerics(destination, model.model, args.check_video, size)


if __name__ == "__main__":
    main()

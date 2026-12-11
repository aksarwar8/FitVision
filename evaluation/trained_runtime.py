"""Compare the trained detector's CPU export with its original checkpoint."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from fitvision.equipment import DetectionConfig, YoloXDetector
from fitvision.equipment.dataset import dataset_rows, samples
from fitvision.equipment.detector import preprocess
from fitvision.equipment.sources import file_digest, read_json, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("selection", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    import cv2
    import torch
    from libreyolo import LibreYOLO

    selection = read_json(args.selection)
    if (selection["split"] != "val" or file_digest(args.model) != selection["model_sha256"]
            or file_digest(args.data / "manifest.json") != selection["manifest_sha256"]):
        raise ValueError("Validation profile does not match this model and dataset.")

    threads, size = selection["threads"], selection["input_size"]
    config = DetectionConfig(selection["chosen"]["confidence"], selection["chosen"]["nms"])
    torch.set_num_threads(threads)
    cv2.setNumThreads(threads)
    network = LibreYOLO(str(args.checkpoint.resolve()), device="cpu").model.eval()
    network.head.export = True
    adapters = {}
    init = {}
    for backend in ("opencv", "ort"):
        start = perf_counter()
        adapters[backend] = YoloXDetector(args.model, size, config, backend=backend, threads=threads)
        init[backend] = (perf_counter() - start) * 1000

    validation = list(samples(args.data, dataset_rows(args.data), "val"))
    errors = {backend: np.zeros(2) for backend in adapters}
    timings = {backend: [] for backend in adapters}
    with torch.inference_mode():
        for index, sample in enumerate(validation):
            tensor, _ = preprocess(sample.image, size)
            reference = network(torch.from_numpy(tensor)).numpy()
            for backend in adapters:
                delta = abs(adapters[backend].forward(tensor) - reference)
                errors[backend] = np.maximum(errors[backend], [delta[..., :4].max(), delta[..., 4:].max()])
            ordered = tuple(adapters) if index % 2 == 0 else tuple(reversed(adapters))
            for backend in ordered:
                start = perf_counter()
                adapters[backend].detect(sample.image)
                timings[backend].append((perf_counter() - start) * 1000)

    rows = {
        backend: {
            "init_ms": init[backend],
            "detector_p50_ms": float(np.median(timings[backend])),
            "detector_p95_ms": float(np.percentile(timings[backend], 95)),
            "max_absolute_box_pixels": float(errors[backend][0]),
            "max_absolute_probability": float(errors[backend][1]),
        }
        for backend in adapters
    }
    write_json(args.output, {
        "model_sha256": selection["model_sha256"], "checkpoint_sha256": file_digest(args.checkpoint),
        "split": "val", "images": len(validation), "threads": threads, "backends": rows,
    })
    if any(pixels >= .1 or probability >= .0005 for pixels, probability in errors.values()):
        raise ValueError("The trained export exceeded the established numerical tolerance.")


if __name__ == "__main__":
    main()

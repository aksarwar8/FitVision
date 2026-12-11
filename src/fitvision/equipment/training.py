"""Train and export YOLOX-Nano in the isolated equipment training environment."""

import csv
import hashlib
import random
import shutil
import sys
import urllib.request
from importlib.metadata import version
from itertools import chain
from math import isfinite
from pathlib import Path

import cv2
import numpy as np

from .dataset import dataset_rows, samples
from .detector import CLASSES, YoloXDetector, validate_size
from .sources import file_digest, read_json, write_json

PRETRAINED_REVISION = "143ea34048ceeefceeb452132933635654a52919"
PRETRAINED_URL = (
    f"https://huggingface.co/LibreYOLO/LibreYOLOXn/resolve/{PRETRAINED_REVISION}/LibreYOLOXn.pt"
)
PRETRAINED_SHA256 = "44ff16f307260616a171fbbae74befe3a5f7a764cdf31d923221fbf046fd4746"


def check_review(root: Path, stats_path: Path, review_path: Path) -> dict:
    stats, review = read_json(stats_path), read_json(review_path)
    digest = file_digest(root / "manifest.json")
    if stats["manifest_sha256"] != digest or review.get("manifest_sha256") != digest:
        raise ValueError("The audit and quality review must match this dataset manifest.")
    if review.get("stats_sha256") != file_digest(stats_path):
        raise ValueError("The quality review must name the SHA-256 of the audited stats.json.")
    if review.get("approved") is not True or not str(review.get("review_notes") or "").strip():
        raise ValueError("Supply a recorded dataset review covering rights, coverage, labels and duplicates.")
    for split in ("train", "val", "test"):
        for label in CLASSES:
            if stats["splits"][split]["boxes"][label] < 1:
                raise ValueError(f"{split} has no {label} boxes.")
    return stats


def stage_training(root: Path, stats: Path, review: Path, output: Path) -> None:
    """Stage train/val media and the audit, leaving test media outside Kaggle."""
    check_review(root, stats, review)
    rows = dataset_rows(root)
    for _ in chain.from_iterable(samples(root, rows, split) for split in ("train", "val", "test")):
        pass
    output.mkdir(parents=True, exist_ok=False)
    for kind in ("images", "labels"):
        for split in ("train", "val"):
            source = root / kind / split
            shutil.copytree(source, output / kind / split)
    shutil.copyfile(root / "manifest.json", output / "manifest.json")
    shutil.copyfile(stats, output / "stats.json")
    shutil.copyfile(review, output / "review.json")


def train(args, *, pretrained_release=(PRETRAINED_URL, PRETRAINED_SHA256, "LibreYOLOXn.pt"),
          training_root=None, training_options=None) -> None:
    import torch
    import torchvision
    from libreyolo import LibreYOLO

    validate_size(args.size)
    if (min(args.epochs, args.batch, args.patience, args.save_period) < 1 or args.batch < 2
            or args.workers < 0 or not 0 <= args.seed < 2**32 or not isfinite(args.lr)
            or args.lr <= 0 or not 0 <= args.mosaic <= 1 or not 0 <= args.mixup <= 1):
        raise ValueError("Invalid training hyperparameters.")
    if args.device == "0" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Select a Kaggle GPU accelerator or explicitly use --device cpu.")
    if args.cpu_threads < 1:
        raise ValueError("CPU thread count must be positive.")
    torch.set_num_threads(args.cpu_threads)
    root = args.data.resolve()
    check_review(root, root / "stats.json", root / "review.json")
    rows = dataset_rows(root)
    counts = {}
    for split in ("train", "val"):
        counts[split] = sum(1 for _ in samples(root, rows, split))
    if args.batch > counts["train"] and training_root is None:
        raise ValueError("Batch size exceeds the training image count.")

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    url, digest, checkpoint_name = pretrained_release
    checkpoint = args.pretrained
    if checkpoint is None:
        checkpoint = output / checkpoint_name
        with urllib.request.urlopen(url, timeout=60) as response:
            contents = response.read()
        if hashlib.sha256(contents).hexdigest() != digest:
            raise ValueError("Downloaded pretrained checkpoint failed SHA-256 verification.")
        checkpoint.write_bytes(contents)
    if file_digest(checkpoint) != digest:
        raise ValueError("Pretrained checkpoint differs from the pinned Apache-2.0 release.")

    # JSON is valid YAML. Generate paths on the current machine and expose only train/val.
    data_yaml = output / "data.yaml"
    write_json(data_yaml, {"path": (training_root or root).resolve().as_posix(), "train": "images/train",
                           "val": "images/val", "nc": len(CLASSES), "names": CLASSES})
    for name in ("stats.json", "review.json"):
        shutil.copyfile(root / name, output / name)
    settings = {
        key: getattr(args, key) for key in (
            "epochs", "batch", "size", "lr", "workers", "seed", "device",
            "mosaic", "mixup", "patience", "save_period", "cpu_threads"
        )
    }
    write_json(output / "run.json", {
        **settings, "pretrained_url": url, "pretrained_sha256": digest,
        "python": sys.version, "libreyolo": version("libreyolo"), "torch": str(torch.__version__),
        "torchvision": str(torchvision.__version__), "numpy": np.__version__, "opencv": cv2.__version__,
        "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0) if args.device == "0" else None,
        "amp": args.device == "0", "optimizer": "sgd", "flip_prob": 0.5,
        **(training_options or {}),
    })

    # Seed the newly initialized two-class head before LibreYOLO rebuilds the model.
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    model = LibreYOLO(str(checkpoint.resolve()), device="cpu")
    recipe = {"warmup_epochs": min(3, args.epochs // 5), "no_aug_epochs": min(10, args.epochs // 4)}
    recipe.update(training_options or {})
    results = model.train(
        data=str(data_yaml), project=str(output), name="training", exist_ok=False,
        epochs=args.epochs, batch=args.batch, imgsz=args.size, lr0=args.lr, optimizer="sgd",
        workers=args.workers, seed=args.seed, device=args.device, amp=args.device == "0",
        mosaic_prob=args.mosaic, mixup_prob=args.mixup, flip_prob=0.5,
        patience=args.patience, eval_interval=1, save_period=args.save_period,
        **recipe,
    )
    write_json(output / "metrics.json", results)
    with (output / "learning-curves.csv").open("x", encoding="utf-8", newline="") as stream:
        columns = {
            "precision": "metrics/precision", "recall": "metrics/recall",
            "map50": "metrics/mAP50", "map50_95": "metrics/mAP50-95",
        }
        writer = csv.DictWriter(stream, fieldnames=["epoch", "train_loss", "learning_rate", *columns])
        writer.writeheader()
        for epoch in results["epoch_metrics"]:
            writer.writerow({"epoch": epoch["epoch"], "train_loss": epoch["train_loss"],
                             "learning_rate": epoch["lr"].get("group0"),
                             **{key: epoch["val_metrics"].get(metric) for key, metric in columns.items()}})
    if not results.get("best_checkpoint"):
        raise RuntimeError("Training finished without a validation-selected checkpoint.")
    best = LibreYOLO(results["best_checkpoint"], device="cpu")
    destination = output / "equipment.onnx"
    best.export(format="onnx", output_path=str(destination), imgsz=args.size, batch=1,
                dynamic=False, simplify=False, opset=13, device="cpu")
    probe = np.zeros((args.size, args.size, 3), dtype=np.uint8)
    YoloXDetector(destination, args.size).detect(probe)
    write_json(output / "export.json", {"classes": CLASSES, "size": args.size,
                                       "onnx_sha256": file_digest(destination)})

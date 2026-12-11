"""Generate a compact, hash-linked Phase 10 report and comparison plots."""
import argparse
from pathlib import Path

from fitvision.dataset_training.contracts import canonical_digest
from fitvision.equipment.sources import read_json, write_json


def report(folder, output, plots=None):
    keys=("recognition","recognition_training","segmentation","pose","tracking","phase_readiness",
          "equipment_annotation_summary","nano_historical_metrics","tiny_historical_metrics",
          "nano_historical_run","tiny_historical_run","v1_regression","dashboard_smoke","coco_integrity")
    paths={key:folder/f"phase10_{key}.json" for key in keys}
    rows={key:read_json(path) for key,path in paths.items()}
    recognition=rows["recognition"]
    segments=rows["segmentation"]["models"]
    trackers=rows["tracking"]["arms"]
    detectors={key:rows[f"{key}_historical_metrics"] for key in ("nano","tiny")}
    overview={"input_digest_format":"canonical-json-sha256",
              "inputs":{name:canonical_digest(row) for name,row in rows.items()},
              "recognition":{"windows":recognition["evaluation_windows"],"source_groups":recognition["recordings"],
                             "winner_on_validation":recognition["frozen_validation_winner"],
                             "macro_f1":{k:arm["macro_f1"] for k,arm in recognition["models"].items()},
                             "gates":recognition["promotion_gates"]},
              "equipment":{"new_candidate_counts":rows["equipment_annotation_summary"]["candidate_counts"],
                           "new_accepted_images":rows["equipment_annotation_summary"]["accepted_images"],
                           "new_accepted_boxes":rows["equipment_annotation_summary"]["accepted_boxes"],
                           "validation_ap":{k:arm["map50_95"] for k,arm in detectors.items()},
                           "onnx_parity":{k:rows[f"{k}_historical_run"]["parity"] for k in detectors}},
              "phase":{"can_train":rows["phase_readiness"]["ready_to_train_and_compare"]},
              "viewpoint":{k:arm["macro_f1"] for k,arm in rows["pose"]["viewpoint"]["models"].items()},
              "tracking":{"annotated_frames":rows["tracking"]["annotated_frames"],"groups":rows["tracking"]["groups"],
                          "hota":{k:arm["trackers"]["sort-style"]["hota"] for k,arm in trackers.items()}},
              "segmentation":{"groups":rows["coco_integrity"]["source_count"],
                              "mean_iou":{k:arm["mean_iou"] for k,arm in segments.items()}},
              "regression":{"byte_identical_v1_exports":all(x["matches_v1"] for x in rows["v1_regression"]),
                            "dashboard_checks":rows["dashboard_smoke"]["checks"]},
              "promoted_candidates":[]}
    write_json(output,overview)
    if plots:
        draw(plots,recognition,segments,trackers)


def draw(path,recognition,segments,trackers):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path.mkdir(parents=True,exist_ok=False)
    figure,axes=plt.subplots(1,3,figsize=(14,4.5),layout="constrained")
    plot_recognition=recognition["models"]
    axes[0].barh(list(plot_recognition),[x["macro_f1"] for x in plot_recognition.values()])
    axes[0].set(xlim=(0,1),xlabel="Macro F1",title="Exercise recognition · 53 windows")
    for key,arm in segments.items():
        axes[1].scatter(arm["p95_ms"],arm["mean_iou"],label=key)
    axes[1].set(xscale="log",xlabel="p95 latency (ms)",ylabel="Mean mask IoU",title="Segmentation · 18 photos")
    axes[1].legend()
    for key,arm in trackers.items():
        axes[2].scatter(arm["runtime"]["p95_ms"],arm["trackers"]["sort-style"]["hota"],label=key)
    axes[2].set(xlabel="Proposal p95 (ms)",ylabel="HOTA",title="Person tracking · 8 labeled frames")
    axes[2].legend()
    figure.savefig(path/"phase10-comparisons.png",dpi=160)
    plt.close(figure)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--results",type=Path,default=Path("evaluation/results"))
    parser.add_argument("--plots",type=Path)
    args=parser.parse_args()
    report(args.results,args.output,args.plots)


if __name__=="__main__":
    main()

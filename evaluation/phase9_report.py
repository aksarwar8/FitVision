"""Assemble aggregate evidence, comparative plots and categorized failures."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from fitvision.equipment.sources import file_digest, read_json, write_json
from fitvision.research.corruptions import NAMES


ARTIFACTS=("pose-filters","pose-corruptions","fresh-motion","recognition","segmentation","equipment-final","people",
           "pose-filter-stress")


def summary(reports):
    pose,corrupt,motion,recognition,segments,equipment,people,stress=(reports[key] for key in ARTIFACTS)
    return {
        "scope":"Phase 9 research. Historical development, new independent footage and synthetic impairments are separate.",
        "pose":{
            "summary":pose["summary"],"count_error_latency_frontier":pose["count_error_latency_frontier"],
            "historical_angle_reference":{name:{key:row.get(key) for key in ("angle_mae_deg","angle_refs_matched","lag_relative_to_video_baseline_ms")}
                                          for name,row in pose["methods"]["historical-angles"].items()},
            "per_case":{case:{name:{key:row.get(key) for key in
              ("frames","repetitions","reference_reps","landmark_coverage","rest_second_difference_median_image_diagonal",
               "rest_second_difference_samples","lag_relative_to_video_baseline_ms","lag_peak_correlation",
               "pose_p50_ms","filter_p50_ms","crops","fallbacks")} for name,row in methods.items()} for case,methods in pose["methods"].items()},
            "corruption_curves":corrupt["summary"],"paired_filter_stress":stress["comparisons"]},
        "historical_motion":{"phase":pose["historical_phase"],"viewpoint":pose["historical_viewpoint"]},
        "fresh_motion":motion,
        "recognition":{"cohort_counts":recognition["cohort_counts"],"latency_frontiers":recognition["latency_frontiers"],
                       "models":{name:{**{k:v for k,v in row.items() if k!="cohorts"},
                           "cohorts":{cohort:{k:v for k,v in results.items() if k!="coverage_curve" or cohort=="fresh_external"}
                                      for cohort,results in row["cohorts"].items()}}
                                 for name,row in recognition["models"].items()}},
        "segmentation":{k:v for k,v in segments.items() if k!="fresh_single_clip_results"},
        "equipment":{"corruption_curves":{name:{k:r[k] for k in
            ("map50","map50_95","per_class","cpu_p50_ms","images","boxes")} for name,r in equipment["corruptions"].items()},
                     "clean_operating":equipment["corruptions"]["clean-0"]["operating"],
                     "tiling":{name:{**r,"operating":{k:v for k,v in r["operating"].items() if k!="failure_examples"}}
                               for name,r in equipment["clean_tiling_local_nms"].items()},
                     "validation_selected_tiling_nms":equipment["validation_selected_tiling_nms"],
                     "small_definition":equipment["small_definition"],
                     "training_hard_negative_candidates":equipment["training_hard_negative_candidates"]},
        "people":people,
    }


def save(fig,path):
    fig.savefig(path,dpi=170,bbox_inches="tight",facecolor="white")
    plt.close(fig)


def plots(report,output):
    plt.rcParams.update({"font.family":"DejaVu Sans","axes.spines.top":False,"axes.spines.right":False,
                         "axes.grid":True,"grid.alpha":.23,"figure.facecolor":"white"})
    palette=("#1b7374","#914e37","#3d5f9a","#a18b42","#803b6f","#4a8551","#515666")
    poses={row["method"]:row for row in report["pose"]["corruption_curves"]}
    equipment=report["equipment"]["corruption_curves"]
    fig,grid=plt.subplots(2,2,figsize=(10.5,7),layout="constrained")
    specifications=[(grid[0,0],poses,"coverage","Landmark coverage","clean"),
                    (grid[0,1],poses,"count_mae","Count MAE (repetitions)","clean"),
                    (grid[1,0],poses,"recognition_window_accuracy","Frozen recognition window accuracy","clean"),
                    (grid[1,1],equipment,"map50","Equipment mAP@50, validation","clean-0")]
    for axis,dataset,key,label,clean in specifications:
        for name,color in zip(NAMES,palette,strict=True):
            observed=[dataset[clean][key],dataset[f"{name}-1"][key],dataset[f"{name}-2"][key]]
            axis.plot((0,1,2),observed,marker="o",label=name,color=color,linewidth=1.6,markersize=4)
        axis.set_xticks((0,1,2),("Clean","Mild","Severe"))
        axis.set_title(label,loc="left")
    grid[0,1].legend(ncol=2,frameon=False,fontsize=8)
    fig.suptitle("Paired synthetic corruptions on historical footage",fontsize=15)
    save(fig,output/"robustness-curves.png")

    fig,(axis,view)=plt.subplots(1,2,figsize=(12,5),layout="constrained")
    cohort="fresh_external"
    for method,result in report["recognition"]["models"].items():
        row=result["cohorts"][cohort]
        if "batched_predict_ms_per_window" not in row:
            continue
        axis.scatter(row["batched_predict_ms_per_window"],row["forced_macro_f1"],color="#1b7374",s=35)
    front=report["recognition"]["latency_frontiers"][cohort]
    for row in front:
        axis.annotate(row["method"],(row["ms"],row["forced_macro_f1"]),xytext=(4,6),textcoords="offset points",fontsize=7)
    axis.set_xscale("log")
    axis.set(xlabel="Batched CPU ms per window (log)",ylabel="Forced macro F1",title="Fresh recognition and CPU frontier")
    for color,(method,row) in zip(palette,report["fresh_motion"]["viewpoint"].items()):
        accepted=[p for p in row["confidence_vs_coverage"] if p["selective_accuracy"] is not None]
        view.plot([p["coverage"] for p in accepted],[p["selective_accuracy"] for p in accepted],marker="o",
                  label=method,color=color,linewidth=1.4,markersize=4)
    view.set(xlim=(-.01,1.05),ylim=(-.01,1.05),xlabel="Prediction coverage",ylabel="Selective accuracy",
             title="New viewpoint diagnostic, one source group")
    view.legend(frameon=False,fontsize=8)
    save(fig,output/"accuracy-latency-and-abstention.png")


def failures(reports,report,output):
    pose=reports["pose-corruptions"]["methods"]
    equipment=reports["equipment-final"]
    seg=report["segmentation"]
    lines=["# Phase 9 failure cases","","## Visibility and counting","",
           "| Historical case | Condition | Keypoint coverage change | Reps, clean → corrupted |",
           "| --- | --- | ---: | --- |"]
    for name,methods in pose.items():
        clean=methods["clean"]
        worst=min((v for k,v in methods.items() if k!="clean"),key=lambda row:row["landmark_coverage"])
        condition=next(k for k,v in methods.items() if v is worst)
        lines.append(f"| {name} | {condition} | {worst['landmark_coverage']-clean['landmark_coverage']:+.3f} | "
                     f"{clean['repetitions']} → {worst['repetitions']} |")
    fresh=seg["fresh_summary"]
    lines+=["","## Unsupported movement and fragmented segments","",
            f"- Fresh push-up false acceptance as a supported exercise was {fresh['frozen-baseline']['false_accepted_unsupported_fraction']:.1%} "
            f"for the frozen window baseline and {fresh['change']['false_accepted_unsupported_fraction']:.1%} with change persistence.",
            "- Historically cropped footage and fresh TRX curls represent distinct appearance changes. Low-coverage windows and confident domain errors both occur.",
            "","## Equipment missed detections","",
            "| Corruption | Validation image | Misses | False positives | Wrong class |","| --- | --- | ---: | ---: | ---: |"]
    for label in ("clean-0","motion-2","gaussian-2","occlusion-2","rotation-2"):
        cases=equipment["corruptions"][label]["operating"]["failure_examples"]
        for example in sorted(cases,key=lambda row:-(row["misses"]+row["false_positives"]))[:2]:
            lines.append(f"| {label} | {example['image']} | {example['misses']} | {example['false_positives']} | {example['wrong_class']} |")
    lines+=["","## Person proposals","",
            "- The historical partially occluded background person remained difficult. Crop recovery reduced misses while increasing false positives and CPU time.",
            "- HOG whole-person proposals failed on the upper-body framing. The controlled crossing tests cannot substantiate real-world identity recovery.",""]
    (output/"failure-cases.md").write_text("\n".join(lines),encoding="utf-8")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifacts",type=Path)
    parser.add_argument("summary",type=Path)
    parser.add_argument("visuals",type=Path)
    args=parser.parse_args()
    sources={name:args.artifacts/f"{name}.json" for name in ARTIFACTS}
    reports={name:read_json(path) for name,path in sources.items()}
    output=summary(reports)
    output["raw_report_sha256"]={name:file_digest(path) for name,path in sources.items()}
    args.visuals.mkdir(parents=True,exist_ok=False)
    plots(output,args.visuals)
    failures(reports,output,args.visuals)
    write_json(args.summary,output)


if __name__=="__main__":
    main()

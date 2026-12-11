"""Summarize measured Phase 8 artifacts without including source media or weights."""

import argparse
from pathlib import Path
from statistics import mean, median

from fitvision.equipment.sources import file_digest, read_json, write_json


def summarize(root: Path):
    paths = {
        "real": root / "real-benchmark-final.json",
        "people": root / "person-benchmark.json",
        "equipment": root / "equipment-resolution" / "summary.json",
        "cvat": root / "cvat-review-packets" / "packet-summary.json",
        "dashboard": root / "dashboard-smoke-target.json",
    }
    records = {name: read_json(path) for name, path in paths.items()}
    real, people, equipment = (records[key] for key in ("real", "people", "equipment"))
    pose = {}
    pose_backends = {"mediapipe": "mediapipe_baseline", "movenet": "movenet", "phase8": "mediapipe_phase8"}
    for name, key in pose_backends.items():
        reference_clips = [case[key] for case in real["clips"].values()
                           if "mediapipe_baseline" in case and key in case]
        if not reference_clips:
            continue
        counts = [(row["count"], row["reference_repetitions"]) for row in reference_clips
                  if row["count"] is not None and row["reference_repetitions"] is not None]
        pose[name] = {
            "clips": len(reference_clips), "frames": sum(row["frames"] for row in reference_clips),
            "median_clip_pose_p50_ms": median(row["inference_ms"]["p50"] for row in reference_clips),
            "median_clip_pose_p95_ms": median(row["inference_ms"]["p95"] for row in reference_clips),
            "median_clip_full_fps": median(row["decode_and_analysis_fps"] for row in reference_clips),
            "maximum_sampled_rss_mib": max(row["sampled_peak_rss_mib"] for row in reference_clips),
            "mean_clip_landmark_coverage": mean(row["common_landmark_coverage"] for row in reference_clips),
            "mean_clip_angle_coverage": mean(row["common_angle_coverage"] for row in reference_clips),
            "count_pairs_prediction_truth": counts,
            "count_mae": mean(abs(a - b) for a, b in counts) if counts else None,
        }
    boundaries, form = {}, {}
    for name in ("state_machine", "velocity"):
        rows = [case["mediapipe_phase8"]["phase_boundary"][name] for case in real["clips"].values()
                if "mediapipe_baseline" in case]
        matches = sum(row["matches"] for row in rows)
        boundaries[name] = {"references": sum(row["reference_changes"] for row in rows), "matches": matches,
                            "matched_mae_ms": sum(row["absolute_error_sum_ms"] for row in rows) / matches
                            if matches else None}
    for name, case in real["clips"].items():
        if "mediapipe_baseline" not in case:
            continue
        coached = case["mediapipe_phase8"]
        form[name] = {key: coached[key] for key in ("rep_quality", "findings", "feedback",
                                                    "world_frames", "projected_estimated_angle_gap_deg",
                                                    "coach_ms")}
        form[name]["frames"] = coached["frames"]
    segmentation = real["clips"]["natural-w13"]["mediapipe_phase8"]["workout_segmentation"]
    return {
        "input_sha256": {name: file_digest(path) for name, path in paths.items()},
        "cohort_sha256": real["cohort_sha256"],
        "phase_classification": real["phase_classification"], "phase_boundaries": boundaries,
        "viewpoint": real["viewpoint_confusion"], "real_pose_benchmark": pose,
        "hand_marked_projected_angle_error": real["clips"]["historical-angles"]["hand_marked_projected_angle_error"],
        "clip_diagnostics": {name: {key: cases.get(key) for key in
                             ("diagnostic", "mediapipe_baseline", "movenet", "cross_model_angle_agreement")}
                             for name, cases in real["clips"].items() if "mediapipe_baseline" in cases},
        "coaching_and_3d": form,
        "natural_workout_segmentation": {
            name: {key: value for key, value in row.items() if key != "intervals"} for name, row in segmentation.items()},
        "people": people,
        "equipment_resolution_validation": [{
            "size": job["size"], "map50": job["validation"]["map50"], "map50_95": job["validation"]["map50_95"],
            "dumbbell_ap50": job["validation"]["per_class"]["dumbbell"]["ap50"],
            "median_cpu_ms": job["validation"]["cpu"]["ap_detect_median_ms"], "selection": job["selection"],
        } for job in equipment["runs"]],
        "train_hard_negatives": len(equipment["training_hard_negatives"]),
        "cvat_handoff": records["cvat"], "dashboard_smoke": records["dashboard"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifacts", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write_json(args.output, summarize(args.artifacts))


if __name__ == "__main__":
    main()

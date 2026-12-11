"""Compare real pose-only and trained-equipment app runs with frozen settings."""

import argparse
from pathlib import Path

import cv2

from fitvision.equipment.sources import file_digest, read_json, write_json
from fitvision.workout_v2 import V2Options

from evaluation.profile_v2 import profile

CASES = (
    ("artifacts/phase31/bodyweight-squat-eval.avi", "squat", 1, "danielflefil"),
    ("artifacts/phase31/straight-curl-eval.avi", "bicep-curl", 2, "colossus-fitness"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("equipment", type=Path)
    parser.add_argument("selection", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--pose", type=Path, default=Path("models/pose_landmarker_lite.task"))
    parser.add_argument("--segmentation", type=Path, default=Path("models/selfie_segmenter_landscape.tflite"))
    args = parser.parse_args()
    chosen = read_json(args.selection)
    if chosen["model_sha256"] != file_digest(args.equipment) or chosen["split"] != "val":
        raise ValueError("Expected frozen validation settings for this equipment model.")
    basic = V2Options(motion_details=True)
    equipped = V2Options(equipment_model=args.equipment, equipment_selection=args.selection,
                         model_size=chosen["input_size"], backend=chosen["backend"],
                         runtime_threads=chosen["threads"], motion_details=True)
    combined = V2Options(equipment_model=args.equipment, equipment_selection=args.selection,
                         model_size=chosen["input_size"], backend=chosen["backend"],
                         runtime_threads=chosen["threads"], segmentation_model=args.segmentation,
                         motion_details=True)
    runs = []
    existing_threads = cv2.getNumThreads()
    cv2.setNumThreads(2)
    try:
        for case_id, (video, exercise, count, group) in enumerate(CASES):
            path = Path(video)
            variants = [("pose", basic), ("equipment", equipped), ("equipment-and-mask", combined)]
            for mode, options in variants[case_id:] + variants[:case_id]:
                scored = profile(path, args.pose, options, exercise)
                runs.append({"video": path.name, "source": group, "mode": mode, "exercise": exercise,
                             "video_sha256": file_digest(path), "reference_reps": count,
                             "absolute_count_error": abs(scored["fixed_reps"] - count), **scored})
    finally:
        cv2.setNumThreads(existing_threads)
    write_json(args.output, {"equipment_sha256": file_digest(args.equipment),
                             "validation_selection_sha256": file_digest(args.selection),
                             "equipment_control": "pilot validation thresholds, stride 1 fixed before run",
                             "opencv_threads": 2, "runs": runs})


if __name__ == "__main__":
    main()

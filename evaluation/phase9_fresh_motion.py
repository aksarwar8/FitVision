"""Score Phase 9 phase and viewpoint heuristics on new manually reviewed spans."""

import argparse
from pathlib import Path

import cv2

from evaluation.phase9_pose import collect, summarize, temporal_scores
from fitvision.equipment.sources import file_digest, read_json, write_json
from fitvision.research.corruptions import Corruption


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("media",type=Path)
    parser.add_argument("references",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--pose",type=Path,default=Path("models/pose_landmarker_lite.task"))
    args=parser.parse_args()
    cv2.setNumThreads(2)
    videos={row["id"]:row for row in read_json(args.media)}
    cases=[]
    for row in read_json(args.references):
        clip=videos[row["id"]]
        cases.append({**clip,**row,"path":clip["video"],"group":clip["source_id"]})
    results={row["id"]:temporal_scores(row,collect(row,args.pose,Corruption(),stride=1)) for row in cases}
    report=summarize(cases,results)
    write_json(args.output,{"references_sha256":file_digest(args.references),
                            "source_groups":len({row["group"] for row in cases}),
                            "reference_notes":"Manual half-second contact sheet boundaries; 180ms frame guard; one new production group.",
                            "phase":report["historical_phase"],"viewpoint":report["historical_viewpoint"]})


if __name__=="__main__":
    main()

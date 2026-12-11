"""Audit the historical six-state phase references and prepare independent annotation tasks."""
import argparse
import csv
from pathlib import Path

from fitvision.dataset_training.phases import LABELS, readiness
from fitvision.equipment.sources import read_json, write_json


def audit(historical, sources):
    assets={clip["id"]:source for source in sources for clip in source["clips"]}
    observations=[{"source_group":assets[row["id"]]["source_id"],
                   "subject_group":assets[row["id"]]["subject_id"],"stop_ms":row["stop_ms"],
                   "phases":row["phases"],"review_status":"reviewed","role":"diagnostic"}
                  for row in historical]
    result=readiness(observations,{"diagnostic":1,"train":2,"validation":1,"calibration":1,"test":3})
    return {"historical_clips":len(observations),
            "historical_groups":len({r["source_group"] for r in observations}),
            "vocabulary":LABELS,**result,"scope":"Existing scored clips are retained as historical diagnostics."}


def task_sheet(inventory, output):
    fields=("id","source_group","subject_group","source_start_s","source_end_s","provenance",
            "exercise","start_ms","end_ms","phase","labeler","reviewer","review_status","notes")
    with output.open("x",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fields,extrasaction="ignore")
        writer.writeheader()
        for entry in inventory:
            for clip in entry["clips"]:
                writer.writerow(dict(clip,source_group=entry["source_id"],subject_group=entry["subject_id"],
                                     provenance=entry["provenance"],exercise=clip["label"]))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--historical",type=Path,default=Path("evaluation/results/phase9_fresh_phases.json"))
    parser.add_argument("--old-sources",type=Path,default=Path("evaluation/results/phase9_external_inventory.json"))
    parser.add_argument("--new-sources",type=Path,default=Path("evaluation/results/phase10_recognition_inventory.json"))
    parser.add_argument("--review-template",type=Path)
    args=parser.parse_args()
    write_json(args.output,audit(read_json(args.historical),read_json(args.old_sources)))
    if args.review_template:
        task_sheet(read_json(args.new_sources),args.review_template)


if __name__=="__main__":
    main()

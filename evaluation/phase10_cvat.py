"""Build split-isolated CVAT image packets and development-only XML draft rectangles."""
import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
from pathlib import Path
import re
from zipfile import ZipFile, ZIP_DEFLATED
from xml.etree import ElementTree as ET

import cv2
import numpy as np

from fitvision.equipment import CLASSES, DetectionConfig, YoloXDetector
from fitvision.equipment.sources import check_groups, file_digest, read_json, write_json


def draft_xml(rows, pixels, detector, output):
    root=ET.Element("annotations")
    ET.SubElement(root,"version").text="1.1"
    for index,row in enumerate(rows):
        name=row["name"]
        picture=cv2.imdecode(np.frombuffer(pixels[name],np.uint8),cv2.IMREAD_COLOR)
        h,w=picture.shape[:2]
        image=ET.SubElement(root,"image",id=str(index),name=name,width=str(w),height=str(h))
        for proposal in detector.detect(picture):
            coordinates=dict(zip(("xtl","ytl","xbr","ybr"),(f"{v:.3f}" for v in proposal.box.xyxy),strict=True))
            ET.SubElement(image,"box",label=CLASSES[proposal.class_id],source="auto",occluded="0",z_order="0",**coordinates)
    ET.ElementTree(root).write(output,encoding="utf-8",xml_declaration=True)
    return len(root.findall(".//box"))


def packet(expansion, inventory, output, model=None):
    groups=defaultdict(list)
    review=read_json(inventory)
    pixels={}
    with ZipFile(expansion) as archive:
        previous=read_json_bytes(archive.read("frames.json"))
        if any(r["split"]!="train" for r in previous):
            raise ValueError("Historical expansion may contain development candidates only.")
        for r in previous:
            pixels[r["name"]]=archive.read("images/"+r["name"])
    for row in review:
        source=Path(row["image"])
        if file_digest(source)!=row["video_sha256"]:
            raise ValueError(f"Original still changed: {source}")
        image=cv2.imread(str(source))
        encoded,png=cv2.imencode(".png",image)
        if not encoded:
            raise ValueError(f"Cannot prepare {source}")
        pixels[row["name"]]=png.tobytes()
    records=previous+review
    check_groups(records)
    names=set()
    hashes={}
    for row in records:
        name=row["name"]
        group=row["group"]
        if (name in names or not re.fullmatch(r"[a-z0-9_-]+\.png",name)
                or not re.fullmatch(r"[a-z0-9_-]+",group)):
            raise ValueError(f"Unsafe or repeated candidate name: {name}")
        names.add(name)
        digest=sha256(pixels[name]).hexdigest()
        if hashes.setdefault(digest,row["split"])!=row["split"]:
            raise ValueError("Exact duplicate candidate crosses split boundaries.")
        groups[row["split"],group].append(row)
    detector=YoloXDetector(model,320,DetectionConfig(.15,.30),backend="ort",threads=2) if model else None
    output.mkdir(parents=True,exist_ok=False)
    report=[]
    for (split,group),rows in sorted(groups.items()):
        folder=output/split/group
        folder.mkdir(parents=True)
        rows=sorted(rows,key=lambda r:r["name"])
        write_json(folder/"records.json",
                   [{**row,"candidate_sha256":sha256(pixels[row["name"]]).hexdigest()} for row in rows])
        with ZipFile(folder/"images.zip","x",ZIP_DEFLATED) as archive:
            for row in rows:
                archive.writestr(row["name"],pixels[row["name"]])
        with (folder/"review.csv").open("x",encoding="utf-8",newline="") as handle:
            fields=("name","split","group","source_id","license","provenance","creator","timestamp_ms",
                    "review_status","second_reviewer","visibility","scale","negative_confirmed","notes")
            writer=csv.DictWriter(handle,fields,extrasaction="ignore")
            writer.writeheader()
            for row in rows:
                writer.writerow(row)
        drafts=0
        if detector is not None and split=="train":
            drafts=draft_xml(rows,pixels,detector,folder/"DRAFT-cvat.xml")
        report.append({"split":split,"group":group,"candidates":len(rows),"unreviewed_draft_boxes":drafts})
    counts=Counter()
    for row in records:
        counts[row["split"]]+=1
    return {"candidate_counts":dict(counts),"source_group_packets":report,
            "accepted_images":0,"accepted_boxes":0,"mining_or_draft_model_sha256":file_digest(model) if model else None,
            "asset_set":"Historical training candidates plus source-distinct DVIDS photos. Roles provisional until review."}


def read_json_bytes(contents):
    import json
    return json.loads(contents.decode("utf-8-sig"))


def assemble(packets, output):
    """Promote only twice-reviewed candidates to the conversion input."""
    plan=[]
    for records_path in sorted(packets.glob("*/*/records.json")):
        folder=records_path.parent
        records=read_json(records_path)
        with (folder/"review.csv").open(encoding="utf-8-sig",newline="") as stream:
            marks=list(csv.DictReader(stream))
        by_name={row["name"]:row for row in marks}
        if len(by_name)!=len(marks) or set(by_name)!={row["name"] for row in records}:
            raise ValueError(f"Review rows differ from candidate inventory: {folder}")
        for row in records:
            mark=by_name[row["name"]]
            status=mark["review_status"].strip().lower()
            if status not in ("","accept","reject"):
                raise ValueError(f"Invalid review status for {row['name']}.")
            if status!="accept":
                continue
            reviewer=mark["second_reviewer"].strip()
            negative=mark["negative_confirmed"].strip().lower()
            if not reviewer or negative not in ("yes","no"):
                raise ValueError(f"Accept requires a second reviewer and explicit negative status: {row['name']}")
            plan.append((folder,{**row,"review_negative":negative=="yes"}))
    if {row["split"] for _,row in plan}!={"train","val","test"}:
        raise ValueError("Reviewed conversion needs accepted images in all three splits.")
    check_groups([row for _,row in plan])
    output.mkdir(parents=True,exist_ok=False)
    for split in ("train","val","test"):
        (output/split).mkdir()
    for folder,row in plan:
        with ZipFile(folder/"images.zip") as archive:
            raw=archive.read(row["name"])
        if sha256(raw).hexdigest()!=row["candidate_sha256"]:
            raise ValueError(f"Candidate pixels changed: {row['name']}")
        (output/row["split"]/row["name"]).write_bytes(raw)
    write_json(output/"frames.json",[row for _,row in plan])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assemble",action="store_true")
    for key in ("expansion","inventory","output"):
        parser.add_argument(key,type=Path,nargs="?" if key=="output" else None)
    parser.add_argument("--model",type=Path)
    args=parser.parse_args()
    if args.assemble and args.output is None and args.model is None:
        assemble(args.expansion,args.inventory)
    elif not args.assemble and args.output is not None:
        write_json(args.output/"packet-summary.json",packet(args.expansion,args.inventory,args.output,args.model))
    else:
        parser.error("Supply an expansion, inventory and output, or --assemble PACKETS OUTPUT.")


if __name__=="__main__":
    main()

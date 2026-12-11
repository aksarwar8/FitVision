"""Extract reviewed public-domain Phase 9 intervals without redistributing media."""

import argparse
from pathlib import Path
import subprocess

import cv2

from fitvision.equipment.sources import file_digest, read_json, write_json


def extract(source, output, a, b, crop=None):
    if output.exists():
        return
    cap=cv2.VideoCapture(str(source))
    writer=None
    partial=output.with_suffix(".partial.avi")
    try:
        fps=cap.get(cv2.CAP_PROP_FPS)
        if fps<=0:
            raise ValueError(f"Could not decode original: {source}")
        first,last=round(a*fps),round(b*fps)
        if not cap.set(cv2.CAP_PROP_POS_FRAMES,first):
            raise ValueError(f"Cannot seek to {a} s in {source}.")
        sample=0
        for i in range(first,last):
            if not cap.grab():
                raise ValueError(f"Truncated input {source} at frame {i}.")
            target=round(first+sample*fps/10)
            if i<target:
                continue
            sample+=1
            ok,image=cap.retrieve()
            if not ok:
                raise ValueError(f"Unreadable input {source} at frame {i}.")
            h,w=image.shape[:2]
            if crop:
                x1,y1,x2,y2=crop
                image=image[round(y1*h):round(y2*h),round(x1*w):round(x2*w)]
                h,w=image.shape[:2]
            shape=min(640,w),round(h*min(640,w)/w)
            if writer is None:
                writer=cv2.VideoWriter(str(partial),cv2.VideoWriter_fourcc(*"MJPG"),10.,shape)
                if not writer.isOpened():
                    raise OSError(f"Cannot create {partial}")
            writer.write(cv2.resize(image,shape,interpolation=cv2.INTER_AREA))
    finally:
        cap.release()
        if writer:
            writer.release()
    partial.replace(output)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inventory",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--fetch",action="store_true")
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    rows=[]
    for group in read_json(args.inventory):
        original=args.output/f"{group['asset']}.mp4"
        if not original.is_file() and args.fetch:
            subprocess.run(["curl.exe","-fL","--retry","2","--max-time","90",group["download"],"-o",str(original)],check=True)
        if file_digest(original)!=group["source_sha256"]:
            raise ValueError(f"Verified original changed: {original}")
        for span in group["clips"]:
            output=args.output/f"{span['id']}.avi"
            extract(original,output,span["source_start_s"],span["source_end_s"],span.get("crop"))
            digest=file_digest(output)
            if digest!=span["expected_sha256"]:
                raise ValueError(f"Extracted clip differs from the reviewed frames: {output}")
            rows.append({**group,**span,"video":output.resolve().as_posix(),"sha256":digest,"split":"test"})
            rows[-1].pop("clips")
    write_json(args.output/"verified-clips.json",rows)


if __name__=="__main__":
    main()

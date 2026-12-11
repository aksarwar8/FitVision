"""Fetch the public, digest-pinned default pose asset."""
import argparse
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

from .registry import POSE_SHA, sha256_file

POSE_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/"
    "float16/1/pose_landmarker_lite.task"
)


def fetch(output):
    if output.is_file():
        if sha256_file(output)!=POSE_SHA:
            raise ValueError("Existing pose checkpoint does not match the default digest.")
        return
    output.parent.mkdir(parents=True,exist_ok=True)
    with NamedTemporaryFile(dir=output.parent,delete=False) as stream:
        pending=Path(stream.name)
        try:
            with urlopen(POSE_URL,timeout=30) as response:
                shutil.copyfileobj(response,stream)
            stream.close()
            if sha256_file(pending)!=POSE_SHA:
                raise ValueError("Public MediaPipe checkpoint failed SHA-256 verification.")
            pending.replace(output)
        finally:
            stream.close()
            pending.unlink(missing_ok=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    fetch(p.parse_args().output)


if __name__=="__main__":
    main()

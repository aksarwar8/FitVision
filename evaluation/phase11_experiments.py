"""Archive a reproducible local run without copying model files or private media."""
import argparse
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import platform
import subprocess
from datetime import datetime, timezone

from fitvision.equipment.sources import file_digest, read_json, write_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("config",type=Path,help="JSON containing parameters and data roles")
    p.add_argument("report",type=Path,help="Machine-readable run results")
    p.add_argument("output",type=Path)
    p.add_argument("--checkpoint",action="append",default=[],type=Path)
    args=p.parse_args()
    libs={}
    for dependency in ("fitvision","numpy","mediapipe","opencv-contrib-python","torch","libreyolo","onnxruntime"):
        try:
            libs[dependency]=version(dependency)
        except PackageNotFoundError:
            continue
    commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    dirty=bool(subprocess.check_output(["git","status","--porcelain","--untracked-files=no"],text=True).strip())
    result={"schema":1,"created_utc":datetime.now(timezone.utc).isoformat(),"commit":commit,
            "tracked_worktree_dirty":dirty,"platform":platform.platform(),"python_version":platform.python_version(),
            "packages":libs,"config_sha256":file_digest(args.config),"config":read_json(args.config),
            "report":args.report.name,"report_sha256":file_digest(args.report),
            "checkpoints":[{"name":path.name,"sha256":file_digest(path)} for path in args.checkpoint],
            "deployment_status":"experimental"}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    write_json(args.output,result)


if __name__=="__main__":
    main()

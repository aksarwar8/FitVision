"""Export the versioned API schema without starting a worker."""
import argparse
from pathlib import Path

from fitvision.equipment.sources import write_json

from .api import create_app
from .config import Settings


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    write_json(args.output,create_app(Settings()).openapi())


if __name__=="__main__":
    main()

"""Score one model on the registered blind TESS panel."""

import argparse
import tempfile
from pathlib import Path

from stride_review_eval import MODEL, SEEDS, digest, evaluate
from verify import PANEL


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="Base Hub ID, local adapter directory, or adapter Hub ID@revision")
    parser.add_argument("seed", type=int, choices=SEEDS)
    parser.add_argument("--panel", type=Path, default=Path("release-data/panel"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if digest((args.panel / "manifest.json").read_bytes()) != PANEL:
        parser.error("Panel differs from the registered evaluation")
    adapter = "" if args.model == MODEL else args.model
    with tempfile.TemporaryDirectory() as temp:
        evaluate(args.panel, adapter, args.seed, args.output or Path(temp) / "scores.json")


if __name__ == "__main__":
    main()

"""Score one reviewer and seed on the primary TESS panel or the weaker-signal diagnostic."""

import argparse
import tempfile
from pathlib import Path

from hub import HUB, released_adapter, resolve_panel
from stride_review_eval import MODEL, SEEDS, evaluate
from verify import PANEL, TRANSFER, panel_metadata, read


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="Base model ID, submitted adapter ID, or local adapter directory")
    parser.add_argument("seed", type=int, choices=SEEDS)
    parser.add_argument("--panel", type=Path, help="Use a local panel instead of downloading it")
    parser.add_argument("--transfer", action="store_true", help="Use the separate 197-star panel at seed 43")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--paired", action="store_true", help="Run both arms together, as in the original experiment")
    args = parser.parse_args()
    if args.transfer and args.seed != 43:
        parser.error("The transfer diagnostic used seed 43 only")
    if args.model == MODEL:
        if args.paired:
            parser.error("A paired run requires an adapter")
        adapter = ""
    elif args.model in ("tuned", HUB["model"]["id"]):
        adapter = str(released_adapter())
    elif args.model and Path(args.model).is_dir():
        adapter = str(Path(args.model).resolve())
    else:
        parser.error("Unknown model. Use Qwen/Qwen3.5-4B, tuned, the submitted Hub ID or a local adapter directory.")
    panel = resolve_panel(args.panel, args.transfer)
    panel_metadata(panel / "manifest.json", TRANSFER if args.transfer else PANEL)
    with tempfile.TemporaryDirectory() as temp:
        evaluate(
            panel,
            adapter,
            args.seed,
            args.output or Path(temp) / "scores.json",
            paired=args.paired,
            cutoffs=read("results.json")["cutoffs"],
        )


if __name__ == "__main__":
    main()

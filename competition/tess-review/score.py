"""Score one reviewer and seed on registered or fresh TESS charts."""

import argparse
import json
import re
import tempfile
from pathlib import Path

from hub import HUB, released_adapter, resolve_panel
from stride_review_eval import MODEL, evaluate
from verify import EVIDENCE, PANEL, TRANSFER, panel_metadata, read


def check_fresh(manifest):
    """Keep external examples separate from the two locked panels."""
    data = json.loads(manifest.read_bytes())
    original = panel_metadata(EVIDENCE / "panel.json", PANEL)
    transfer = panel_metadata(EVIDENCE / "transfer-panel.json", TRANSFER)
    if any(data[k] != original[k] for k in ("prompt", "engine")):
        raise ValueError("Fresh charts require the original prompt and engine")
    labels, records = data["labels"], data["records"]
    if set(records) != set(labels) or set(labels.values()) != {"A", "B"}:
        raise ValueError("Fresh charts need one label each and both classes")
    seen = {row["sha256"] for panel in (original, transfer) for row in panel["records"].values()}
    for key, record in records.items():
        if not re.fullmatch(r"view-[0-9]+", key) or record["sha256"] in seen:
            raise ValueError("Expected anonymous, distinct new charts")
        seen.add(record["sha256"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="Base model ID, submitted adapter ID, or local adapter directory")
    parser.add_argument("seed", type=int)
    parser.add_argument("--panel", type=Path, help="Use a local panel instead of downloading it")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--fresh", action="store_true", help="Score new labeled charts supplied via --panel")
    selection.add_argument("--transfer", action="store_true", help="Use the separate 197-star panel at seed 43")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--paired", action="store_true", help="Run both arms together, as in the original experiment")
    args = parser.parse_args()
    if args.fresh and args.panel is None:
        parser.error("--fresh requires --panel DIRECTORY")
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
    if args.fresh:
        check_fresh(panel / "manifest.json")
    else:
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

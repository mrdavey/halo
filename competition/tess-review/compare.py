"""Run the registered paired comparison in a fresh vLLM process for each seed."""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from statistics import mean

from hub import released_adapter, resolve_panel
from stride_review_eval import SEEDS
from verify import check_adapter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path)
    parser.add_argument("--adapter", type=Path)
    args = parser.parse_args()
    panel = resolve_panel(args.panel, False)
    adapter = args.adapter or released_adapter()
    check_adapter(adapter)
    scores = []
    with tempfile.TemporaryDirectory() as tmp:
        for seed in SEEDS:
            path = Path(tmp) / f"{seed}.json"
            subprocess.run(
                [
                    sys.executable,
                    Path(__file__).with_name("score.py"),
                    adapter,
                    str(seed),
                    "--paired",
                    "--panel",
                    panel,
                    "--output",
                    path,
                ],
                check=True,
            )
            scores.append(json.loads(path.read_bytes())["roc_area"])
    means = {key: mean(run[key] for run in scores) for key in ("base", "adapter")}
    print(json.dumps({"mean_roc_area": means, "gain": means["adapter"] - means["base"]}))  # noqa: T201


if __name__ == "__main__":
    main()

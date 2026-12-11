"""Regrade the archived H100 outputs on CPU. An optional path checks the original weights."""

import argparse
import gzip
import json
from pathlib import Path

from stride_review_eval import SEEDS, digest, evaluate_answers, roc_area

EVIDENCE = Path(__file__).resolve().parent / "evidence"
PANEL = "00268627b7881a663113c8662fa0fd577ed761b56dd58e5d4f19524c7584a635"


def verify(adapter=None):
    manifest = (EVIDENCE / "panel.json").read_bytes()
    panel = json.loads(manifest)
    if digest(manifest) != PANEL or digest((EVIDENCE.parent / "vllm_score.py").read_bytes()) != panel["engine"]:
        raise ValueError("Changed evaluation panel or inference engine")
    training = json.loads((EVIDENCE / "training.json").read_bytes())
    runtime = json.loads((EVIDENCE / "evaluation-runtime.json").read_bytes())
    if runtime["weights"] != training["weights"] or (
        adapter and digest((adapter / "adapter_model.safetensors").read_bytes()) != training["weights"]
    ):
        raise ValueError("Changed adapter")
    results = json.loads((EVIDENCE / "results.json").read_bytes())
    logistic = roc_area(panel["labels"], json.loads((EVIDENCE / "numerical.json").read_bytes()))
    for seed, run in zip(SEEDS, runtime["runs"], strict=True):
        raw = (EVIDENCE / f"seed-{seed}.jsonl.gz").read_bytes()
        decoded = gzip.decompress(raw)
        if run["seed"] != seed or digest(raw) != run["sha256"]:
            raise ValueError(f"Changed seed {seed} log")
        rows = [json.loads(line) for line in decoded.splitlines()]
        expected = results["seeds"][str(seed)]
        scores = {
            name: evaluate_answers(panel["records"], panel["labels"], [r for r in rows if r["arm"] == arm], arm)
            for name, arm in (("base", "base"), ("trained", "adapter"))
        }
        scores["logistic"] = logistic
        if len(rows) != 128 or any(value != expected[arm]["roc_area"] for arm, value in scores.items()):
            raise ValueError(f"Seed {seed} failed reproduction")
        print(seed, scores)  # noqa: T201


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path)
    verify(parser.parse_args().adapter)

"""Score the base model or a pinned LoRA from an exported TESS panel with vLLM."""

import argparse
import hashlib
import json
import math
import shutil
import tempfile
from pathlib import Path

from vllm_score import run_engine

MODEL = "Qwen/Qwen3.5-4B"
REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
SEEDS = (43, 44, 45)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def roc_area(labels, scores):
    if set(labels) != set(scores) or set(labels.values()) != {"A", "B"}:
        raise ValueError("Incomplete evaluation coverage")
    if not all(math.isfinite(v) for v in scores.values()):
        raise ValueError("Nonfinite score")
    p = [scores[k] for k, v in labels.items() if v == "A"]
    b = [scores[k] for k, v in labels.items() if v == "B"]
    return sum((x > y) + 0.5 * (x == y) for x in p for y in b) / (len(p) * len(b))


def evaluate_answers(records, labels, lines, arm):
    values = {}
    for row in lines:
        k = row["case"]
        if row["arm"] != arm or k in values or k not in records or row["sha256"] != records[k]["sha256"]:
            raise ValueError("Unknown, repeated or changed chart")
        if set(row["logits"]) != {"A", "B"}:
            raise ValueError("Wrong answer classes")
        values[k] = row["logits"]["A"] - row["logits"]["B"]
    if set(labels) != set(records):
        raise ValueError("Invalid evaluation labels")
    return roc_area(labels, values)


def evaluate(panel, adapter, seed, output):
    if output.exists():
        raise FileExistsError(output)
    data = json.loads((panel / "manifest.json").read_text())
    if (
        digest((panel / "prompt.txt").read_bytes()) != data["prompt"]
        or digest(Path(__file__).with_name("vllm_score.py").read_bytes()) != data["engine"]
    ):
        raise ValueError("Changed prompt or vLLM code")
    if adapter.startswith("paired:"):
        raise ValueError("Supply a single adapter or omit it for the base model")
    records = data["records"]
    with tempfile.TemporaryDirectory() as work:
        path = Path(work)
        shutil.copyfile(panel / "prompt.txt", path / "prompt.txt")
        views = []
        for key, record in records.items():
            if Path(key).name != key:
                raise ValueError("Unexpected chart name")
            image = (panel / (key + ".png")).read_bytes()
            if digest(image) != record["sha256"]:
                raise ValueError("Changed chart")
            (path / (key + ".png")).write_bytes(image)
            views.append({"case": key, "sha256": record["sha256"]})
        (path / "views.json").write_text(json.dumps(views))
        elapsed = run_engine(path, adapter, "pair", seed, MODEL, REVISION)
        raw = (path / "results.jsonl").read_text().splitlines()
    answers = [json.loads(line) for line in raw]
    score = evaluate_answers(records, data["labels"], answers, "adapter" if adapter else "base")
    result = {
        "seed": seed,
        "model": MODEL,
        "revision": REVISION,
        "adapter": adapter,
        "panel": digest((panel / "manifest.json").read_bytes()),
        "roc_area": score,
        "inference_seconds": elapsed,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as stream:
        json.dump({**result, "answers": answers}, stream, allow_nan=False)
    print(json.dumps(result))  # noqa: T201


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", required=True, type=Path)
    parser.add_argument(
        "--adapter",
        default="",
        help="Local directory or Hugging Face adapter@revision. Omit for base.",
    )
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    evaluate(args.panel, args.adapter, args.seed, args.output)

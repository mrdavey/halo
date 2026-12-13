"""Validate files locally or restore pinned, anonymous Hub inputs."""

import hashlib
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
HUB = json.loads((HERE / "hub.json").read_bytes())
MODEL = "meta-models/Muse-Glimmer-30B"
REVISION = "1297fd7dfeac4598948a5d15886968435c81c2b7"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def remote(kind, patterns):
    repo = HUB[kind]
    if not re.fullmatch("[a-f0-9]{40}", repo["revision"]):
        raise ValueError(f"Missing {kind} revision. Supply a local path or pin the public Hub commit in hub.json.")
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    return Path(
        snapshot_download(repo["id"], repo_type=kind, revision=repo["revision"], allow_patterns=patterns, token=False)
    )


def adapter(model):
    if model == MODEL:
        return None
    root = (
        remote("model", ["adapter_config.json", "adapter_model.safetensors"])
        if model in ("tuned", HUB["model"]["id"])
        else Path(model)
    )
    ref = json.loads((HERE / "evidence/training.json").read_bytes())
    if (
        sha(root / "adapter_config.json") != ref["adapter_config"]
        or sha(root / "adapter_model.safetensors") != ref["adapter_sha256"]
    ):
        raise ValueError("Unexpected adapter configuration or weights")
    return root


def numerical(name, path=None):
    path = path or remote("dataset", [name]) / name
    ref = json.loads((HERE / "evidence/comparison.json").read_bytes())["original_files"]
    if sha(path) != ref[{"train.jsonl": "training", "numbers.jsonl": "numbers"}[name]]:
        raise ValueError(f"Changed {name}")
    return path


def panel(path=None, fresh=False):
    if fresh and path is None:
        raise ValueError("Supply a local --panel for fresh examples")
    root = path or remote("dataset", ["panel/*"]) / "panel"
    manifest = root / "manifest.json"
    if not fresh and manifest.read_bytes() != (HERE / "evidence/panel.json").read_bytes():
        raise ValueError("Evaluation manifest changed")
    meta = json.loads(manifest.read_bytes())
    if set(meta["labels"]) != set(meta["records"]) or set(meta["labels"].values()) != {"A", "B"}:
        raise ValueError("Invalid chart coverage")
    if sha(root / "prompt.txt") != json.loads((HERE / "evidence/panel.json").read_bytes())["prompt"]:
        raise ValueError("Evaluation prompt changed")
    seen = set()
    for key, row in meta["records"].items():
        if not re.fullmatch(r"view-\d+", key) or row["sha256"] in seen or sha(root / (key + ".png")) != row["sha256"]:
            raise ValueError(f"Invalid or duplicate chart {key}")
        seen.add(row["sha256"])
    return root, meta

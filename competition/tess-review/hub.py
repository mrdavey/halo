"""Resolve immutable public inputs for the TESS reviewer, or check a local export."""

import json
import re
import shutil
import tempfile
from pathlib import Path

from stride_review_eval import digest
from verify import check_adapter

HERE = Path(__file__).resolve().parent
HUB = json.loads((HERE / "hub.json").read_bytes())


def snapshot(kind, patterns):
    ref = HUB[kind]
    if not re.fullmatch("[a-f0-9]{40}", ref["revision"]):
        raise ValueError(f"Missing immutable {kind} revision in hub.json. Supply local files for offline use.")
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    return Path(
        snapshot_download(ref["id"], repo_type=kind, revision=ref["revision"], token=False, allow_patterns=patterns)
    )


def released_adapter():
    adapter = snapshot("model", ["adapter_config.json", "adapter_model.safetensors"])
    check_adapter(adapter)
    return adapter


def resolve_panel(panel, transfer):
    if panel is not None:
        return panel
    name = "transfer" if transfer else "panel"
    return snapshot("dataset", [name + "/*"]) / name


def verify_training(directory):
    expected = json.loads((HERE / "sources.json").read_bytes())["arrow"]
    actual = {p.relative_to(directory).as_posix(): digest(p.read_bytes()) for p in directory.rglob("*.arrow")}
    if actual != expected:
        raise ValueError("Training or monitoring shard differs from the registered export")
    if json.loads((directory / "dataset_dict.json").read_bytes()) != {"splits": ["train", "test"]}:
        raise ValueError("Unexpected training split order")
    for name in expected:
        path = directory / name
        state = json.loads((path.parent / "state.json").read_bytes())
        if state["_data_files"] != [{"filename": path.name}]:
            raise ValueError("Unexpected Arrow filename")


def restore_training(dest):
    if dest.exists():
        raise FileExistsError(dest)
    src = snapshot("dataset", ["training/*"]) / "training"
    verify_training(src)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        training = Path(tmp) / "training"
        shutil.copytree(src, training)
        training.rename(dest)

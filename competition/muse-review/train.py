"""Run the four-update recipe in the official Blackwell 1.3.1 image."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml
from inputs import HERE, MODEL, REVISION, numerical, sha


def prepare(output, training=None):
    source = HERE / "train.yaml"
    ref = json.loads((HERE / "evidence/training.json").read_bytes())
    recipe = yaml.safe_load(source.read_text())
    if sha(source) != ref["config"] or (recipe["model_name_or_path"], recipe["model_revision"]) != (MODEL, REVISION):
        raise ValueError("Changed Halo recipe")
    recipe["dataset"] = [str(numerical("train.jsonl", training).resolve())]
    recipe["output_dir"] = str(output.resolve() / "adapter")
    config = output / "config.yaml"
    with config.open("x") as f:
        yaml.safe_dump(recipe, f)
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, help="Local train.jsonl instead of the Hub")
    parser.add_argument("--output", type=Path, help="New directory for this run")
    args = parser.parse_args()
    if args.output:
        args.output.mkdir(parents=True, exist_ok=False)
    output = args.output or Path(tempfile.mkdtemp(prefix="muse-tess-"))
    config = prepare(output, args.training)
    env = {
        **os.environ,
        "CUDA_DEVICE_MAX_CONNECTIONS": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "WANDB_MODE": "disabled",
    }
    subprocess.run([sys.executable, "scripts/training/sft.py", str(config)], check=True, env=env)
    checkpoint = output / "adapter/checkpoint-4"
    if not (checkpoint / "adapter_model.safetensors").is_file():
        raise ValueError("Missing four-step adapter")
    print(checkpoint)  # noqa: T201


if __name__ == "__main__":
    main()

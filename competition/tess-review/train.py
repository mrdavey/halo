"""Launch the registered Halo recipe on verified training files in an external directory."""

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml
from hub import HERE, restore_training, verify_training


def prepare(output, training=None):
    if training is None:
        training = output / "training"
        restore_training(training)
    else:
        verify_training(training)
    config = yaml.safe_load((HERE / "train.yaml").read_text())
    config["dataset"] = [str(training.resolve())]
    config["output_dir"] = str(output.resolve() / "adapter")
    path = output / "recipe.yaml"
    with path.open("x") as stream:
        yaml.safe_dump(config, stream)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, help="Use a verified local training directory")
    parser.add_argument("--output", type=Path, help="New directory for training and checkpoint files")
    args = parser.parse_args()
    if args.output:
        args.output.mkdir(parents=True, exist_ok=False)
    output = args.output or Path(tempfile.mkdtemp(prefix="tess-review-"))
    path = prepare(output, args.training)
    print(f"Halo training output: {output}", flush=True)  # noqa: T201
    subprocess.run([sys.executable, "scripts/training/sft.py", str(path)], check=True)
    checkpoint = output / "adapter/checkpoint-102"
    if not (checkpoint / "adapter_model.safetensors").is_file():
        raise ValueError("Missing checkpoint after 102 updates")
    print(checkpoint)  # noqa: T201


if __name__ == "__main__":
    main()

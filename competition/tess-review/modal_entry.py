"""Train or evaluate the release on one Modal H100."""

import os
import subprocess
import tempfile
import uuid
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("HALO_RELEASE_DATA", "release-data")).resolve()
VOLUME = modal.Volume.from_name(
    os.environ.get("HALO_RELEASE_VOLUME", "halo-tess-review-release"), create_if_missing=True, version=2
)
MOUNT = "/mnt/halo-search"
app = modal.App("halo-tess-review-release")


def halo_image(tag):
    return (
        modal.Image.from_registry(f"public.ecr.aws/whitecircle/halo:{tag}")
        .entrypoint([])
        .env(
            {
                "PYTHONPATH": "/workspace",
                "HF_HOME": MOUNT + "/hf",
                "WANDB_DISABLED": "true",
                "TOKENIZERS_PARALLELISM": "false",
            }
        )
    )


train_image = halo_image("hopper-1.3.0").run_commands("python3 -m pip install --no-cache-dir tilelang==0.1.16")
eval_image = halo_image("vllm-0.32.0-1.3.0").run_commands(
    "python3 -m pip install --no-cache-dir modal==1.7.0",
    'command -v python || ln -s "$(command -v python3)" /usr/local/bin/python',
)
if modal.is_local():
    train_image = train_image.add_local_dir(DATA / "training", remote_path="/workspace/release-data/training")
    train_image = train_image.add_local_file(HERE / "train.yaml", remote_path="/pilot/train.yaml")
    eval_image = eval_image.add_local_dir(DATA / "panel", remote_path="/pilot/panel")
    for filename in (
        "vllm_score.py",
        "stride_review_eval.py",
        "score.py",
        "verify.py",
        "hub.py",
        "hub.json",
        "evidence/training.json",
        "evidence/results.json",
    ):
        eval_image = eval_image.add_local_file(HERE / filename, remote_path="/pilot/" + filename)


@app.function(image=train_image, gpu="H100", volumes={MOUNT: VOLUME}, timeout=650, retries=0, max_containers=1)
def train():
    import yaml  # noqa: PLC0415

    output = Path(MOUNT) / "release" / uuid.uuid4().hex
    output.mkdir(parents=True)
    recipe = yaml.safe_load(Path("/pilot/train.yaml").read_text())
    recipe["output_dir"] = str(output / "adapter")
    path = output / "train.yaml"
    path.write_text(yaml.safe_dump(recipe))
    subprocess.run(["python3", "scripts/training/sft.py", str(path)], cwd="/workspace", check=True)
    checkpoint = output / "adapter/checkpoint-102"
    if not (checkpoint / "adapter_model.safetensors").is_file():
        raise ValueError("Trainer did not produce the expected checkpoint")
    VOLUME.commit()
    return str(checkpoint)


@app.function(image=eval_image, gpu="H100", volumes={MOUNT: VOLUME}, timeout=450, retries=0, max_containers=1)
def score(model, seed):
    # Each call gets its own output even when Modal reuses a container.
    with tempfile.TemporaryDirectory() as temp:
        output = Path(temp) / "scores.json"
        command = ["python3", "/pilot/score.py", model, str(seed), "--panel", "/pilot/panel", "--output", str(output)]
        subprocess.run(command, check=True)
        return output.read_bytes()


@app.local_entrypoint()
def main(action: str, model: str = "Qwen/Qwen3.5-4B", seed: int = 43, output: str = ""):
    if action == "train":
        print(train.remote())  # noqa: T201
    elif action == "score" and output and seed in (43, 44, 45):
        path = Path(output)
        if path.exists():
            raise FileExistsError(path)
        result = score.remote(model, seed)
        with path.open("xb") as stream:
            stream.write(result)
    else:
        raise ValueError("Use train, or score with --output and an evaluation seed")

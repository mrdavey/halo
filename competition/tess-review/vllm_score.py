"""Score the fixed answer tokens in batches using vLLM."""

import argparse
import hashlib
import json
import time
from pathlib import Path

MODEL = "Qwen/Qwen3.5-2B"
REVISION = "15852e8c16360a2fea060d615a32b45270f8a8fc"
MOUNT = "/mnt/halo-search"


def run_engine(directory, adapter, task, seed, model=MODEL, revision=REVISION, tensor_parallel=1):
    from PIL import Image  # noqa: PLC0415
    from transformers import AutoProcessor  # noqa: PLC0415
    from vllm import LLM, SamplingParams  # noqa: PLC0415
    from vllm.lora.request import LoRARequest  # noqa: PLC0415

    processor = AutoProcessor.from_pretrained(model, revision=revision)
    labels = ["A", "B"] if task in ("pair", "vet") else [*("ABCD" if task == "rank" else "ABCDEFGH"), "NONE"]
    if task == "ordinal":
        labels = list("ABCD")
    tokens = [processor.tokenizer.encode(x, add_special_tokens=False) for x in labels]
    if any(len(ids) != 1 for ids in tokens):
        raise ValueError("Answer labels must be single tokens")
    ids = [row[0] for row in tokens]

    def render(text):
        return processor.apply_chat_template(
            [
                {
                    "role": "user",
                    "content": [{"type": "image"}, {"type": "text", "text": text}],
                }
            ],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )

    prompt = render((directory / "prompt.txt").read_text())
    llm = LLM(
        model=model,
        revision=revision,
        seed=seed,
        max_model_len=1024,
        enforce_eager=True,
        enable_lora=True,
        max_lora_rank=16,
        tensor_parallel_size=tensor_parallel,
        gpu_memory_utilization=0.93 if tensor_parallel > 1 else 0.75,
        limit_mm_per_prompt={"image": 1, "video": 0},
    )
    paired = adapter.startswith("paired:")
    adapter = adapter.removeprefix("paired:")
    if adapter:
        path = Path(adapter)
        if not path.is_dir() and (Path(MOUNT) / path).is_dir():
            path = Path(MOUNT) / path
        if not path.is_dir():
            from huggingface_hub import snapshot_download  # noqa: PLC0415

            repo, _, adapter_revision = adapter.partition("@")
            path = Path(snapshot_download(repo, revision=adapter_revision or None))
        request = LoRARequest("transit", 1, str(path))
    else:
        request = None
    requests = [("base", None), ("adapter", request)] if paired else [("adapter" if request else "base", request)]
    params = SamplingParams(temperature=0, max_tokens=1, logprob_token_ids=ids)
    views = json.loads((directory / "views.json").read_text())
    started = time.monotonic()
    with (directory / "results.jsonl").open("w") as stream:
        for i in range(0, len(views), 64):
            batch = views[i : i + 64]
            images = [Image.open(directory / (v["case"] + ".png")).convert("RGB") for v in batch]
            prompts = [{"prompt": prompt, "multi_modal_data": {"image": img}} for img in images]
            if task == "ordinal":
                for item, view in zip(prompts, batch, strict=True):
                    item["prompt"] = render(view["prompt"])
            for arm, active in requests:
                outputs = llm.generate(prompts, params, lora_request=active, use_tqdm=False)
                for view, output in zip(batch, outputs, strict=True):
                    probs = output.outputs[0].logprobs[0]
                    scores = {label: probs[token].logprob for label, token in zip(labels, ids, strict=True)}
                    print(
                        json.dumps(
                            {
                                "arm": arm,
                                "case": view["case"],
                                "sha256": view["sha256"],
                                "logits": scores,
                                **(
                                    {"prompt_sha256": hashlib.sha256(view["prompt"].encode()).hexdigest()}
                                    if task == "ordinal"
                                    else {}
                                ),
                                "choice": max(scores, key=scores.get),
                            }
                        ),
                        file=stream,
                    )
    return time.monotonic() - started


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("adapter")
    parser.add_argument("task", choices=["rank", "dip", "pair", "vet", "ordinal"])
    parser.add_argument("seed", type=int)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--tensor-parallel", type=int, default=1)
    args = parser.parse_args()
    seconds = run_engine(
        args.directory, args.adapter, args.task, args.seed, args.model, args.revision, args.tensor_parallel
    )
    (args.directory / "timing.json").write_text(json.dumps({"engine": "vllm", "inference_seconds": seconds}))

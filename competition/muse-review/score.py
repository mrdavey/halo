"""Evaluate one Muse model and seed on original charts or numerical controls."""

import argparse
import json
from pathlib import Path

from comparison import area
from inputs import HERE, MODEL, REVISION, adapter, numerical, panel


def answer_position(a, b, tokenizer):
    """Find the first answer token from the shared, teacher-forced prefix."""
    changes = [j for j, (x, y) in enumerate(zip(a, b, strict=True)) if x != y]
    if len(changes) != 1 or not changes[0]:
        raise ValueError("Expected one differing answer token")
    j = changes[0]
    tokens = [a[j], b[j]]
    if [tokenizer.decode([t]).strip() for t in tokens] != ["A", "B"]:
        raise ValueError("Unexpected answer tokens")
    return j, tokens


def image_batch(processor, image, prompt):
    user = {"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}]}

    def encode(letter):
        assistant = {"role": "assistant", "content": [{"type": "text", "text": letter}]}
        text = processor.apply_chat_template([user, assistant], tokenize=False, add_generation_prompt=False)
        if prompt not in text:
            raise ValueError("Missing transit question")
        return processor(text=[text], images=[image], return_tensors="pt")

    batch, other = encode("A"), encode("B")
    a, b = batch.input_ids[0].tolist(), other.input_ids[0].tolist()
    j, tokens = answer_position(a, b, processor.tokenizer)
    if not batch["pixel_values"].numel():
        raise ValueError("Missing chart")
    for k in ("input_ids", "attention_mask", "token_type_ids", "mm_token_type_ids", "position_ids"):
        if k in batch and batch[k].shape[-1] == len(a):
            batch[k] = batch[k][..., :j]
    return batch, tokens


def text_batch(tokenizer, prompt, template):
    import torch  # noqa: PLC0415

    def encode(letter):
        messages = [{"role": "user", "content": prompt}, {"role": "assistant", "content": letter}]
        text = tokenizer.apply_chat_template(
            messages, chat_template=template, tokenize=False, add_generation_prompt=False
        )
        return tokenizer(text, add_special_tokens=False).input_ids

    a, b = encode("A"), encode("B")
    j, tokens = answer_position(a, b, tokenizer)
    return {"input_ids": torch.tensor([a[:j]])}, tokens


def run(model, seed, directory=None, numbers=False, fresh=False, retrained=None):
    import torch  # noqa: PLC0415
    from peft import PeftModel  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415
    from transformers import AutoModelForImageTextToText, AutoProcessor, AutoTokenizer, set_seed  # noqa: PLC0415

    set_seed(seed)
    if retrained is not None and model != "tuned":
        raise ValueError("Use tuned with --retrained")
    weights = retrained or adapter(model)
    if numbers:
        if fresh:
            raise ValueError("Fresh panels use charts")
        control = numerical("numbers.jsonl", directory / "numbers.jsonl" if directory else None)
        prompts = {r["case"]: r["prompt"] for r in map(json.loads, control.read_text().splitlines())}
        meta = json.loads((HERE / "evidence/panel.json").read_bytes())
        template = (HERE.parents[1] / "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja").read_text()
        tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, trust_remote_code=False)
    else:
        root, meta = panel(directory, fresh)
        prompt = (root / "prompt.txt").read_text()
        processor = AutoProcessor.from_pretrained(MODEL, revision=REVISION, trust_remote_code=False)

    net = AutoModelForImageTextToText.from_pretrained(
        MODEL, revision=REVISION, dtype=torch.bfloat16, device_map={"": "cuda:0"}, trust_remote_code=False
    ).eval()
    if weights is not None:
        net = PeftModel.from_pretrained(net, str(weights), is_trainable=False).eval()
    scores = {}
    with torch.inference_mode():
        for key in sorted(meta["records"]):
            if numbers:
                batch, tokens = text_batch(tokenizer, prompts[key], template)
            else:
                with Image.open(root / (key + ".png")) as img:
                    batch, tokens = image_batch(processor, img.convert("RGB"), prompt)
            logits = net(**{k: v.to("cuda") for k, v in batch.items()}, use_cache=False).logits[0, -1, tokens].float()
            scores[key] = (logits[0] - logits[1]).item()
    return {
        "model": model,
        "seed": seed,
        "retrained": bool(retrained),
        "fresh": fresh,
        "numbers": numbers,
        "roc_auc": area(meta["labels"], scores),
        "margins": scores,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("seed", type=int)
    parser.add_argument("--panel", type=Path, help="Local panel folder or, with --numbers, data root")
    parser.add_argument("--numbers", action="store_true")
    parser.add_argument("--fresh", action="store_true", help="Validate an independent chart panel")
    parser.add_argument("--retrained", type=Path, help="Evaluate a different local fit as tuned")
    args = parser.parse_args()
    print(  # noqa: T201
        json.dumps(run(args.model, args.seed, args.panel, args.numbers, args.fresh, args.retrained), allow_nan=False)
    )

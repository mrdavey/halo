---
base_model: Qwen/Qwen3.5-4B
base_model_relation: adapter
library_name: peft
license: apache-2.0
datasets:
- daveytea/halo-tess-review
tags: [astronomy, tess, lora, halo, image-text-to-text]
---
# A second opinion for TESS transit review

Trained with [Halo](https://github.com/whitecircle/halo) for the **White Circle Halo Competition** by @mrdavey. This PEFT adapter ranks transiting planets against eclipsing binaries given an existing period and event time. It reads charts from two TESS visits. It cannot find an orbit, confirm a planet or identify the star that dimmed.

[Interactive writeup](https://huggingface.co/spaces/daveytea/halo-search) · [Dataset](https://huggingface.co/datasets/daveytea/halo-tess-review) · [Code and recipe](https://github.com/mrdavey/halo/tree/codex/qwen4b-release/competition/tess-review)

## Evidence

| Reviewer | ROC AUC on 64 unseen stars | Planets retained on 197 other stars | Binaries accepted there |
|---|---:|---:|---:|
| Untuned Qwen | 0.6440 | 31/33 | 154/164 |
| Halo adapter | 0.9329 | 31/33 | 72/164 |
| Numerical logistic regression | 0.9863 | 32/33 | 40/164 |

The primary panel contains 32 matched pairs. The mean uses inference seeds 43, 44 and 45 on one fit. The independent unit is a pair of stars. The weaker-signal diagnostic uses seed 43 and cutoffs set on 34 monitoring stars. Two planets passed only the adapter cutoff and two passed only the base cutoff. These selected samples cannot estimate yield in the wider sky. Use numerical review first and keep human oversight.

## Training and use

We trained a rank-16 LoRA with alpha 32 on the language attention projections of [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a). Halo 1.3.0 ran one supervised epoch on one Modal H100, with seed 42, learning rate 0.0001, four charts per update and 102 updates. The 408 charts come from 102 training stars. Monitoring and both evaluations use disjoint stars.

Use the exact renderer and prompt in the release. Higher log P(A) minus log P(B) favors a planet. The evaluator uses the pinned base processor, temperature zero and one output token. Run in the Halo vLLM 0.32.0-1.3.0 image from the competition fork.

```sh
python competition/tess-review/score.py daveytea/halo-tess-qwen35-4b 43
```

The adapter weights have SHA-256 `8d8119ab997345a0ddf927e0fe9db6d810b19bbdb1e2b8879a88d6d0befebf04`. The adapter follows the base model’s Apache-2.0 license. [Data provenance and credits](https://huggingface.co/datasets/daveytea/halo-tess-review).

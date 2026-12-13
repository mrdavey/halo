# A second opinion for TESS transit review

## Track

- Track: `ft-hf`
- Model: `Qwen/Qwen3.5-4B`
- Best-use tracks: `modal`
- Team lead: @mrdavey
- Branch of the public fork that holds the final code: `codex/qwen4b-release` in `mrdavey/halo`

## What changed and why

A stellar eclipse can look like a planet crossing its star. We used Halo supervised fine-tuning to teach a rank-16 LoRA to read two TESS visits at a supplied orbit. We trained once on 408 charts from 102 stars, calibrated on 34 other stars and evaluated on 32 unseen planet–binary pairs.

## Result

Mean ROC AUC rose from **0.6440 to 0.9329**. The paired 95% interval for the gain was 0.1646 to 0.4178. Both arms saw identical images and prompts on one H100 with vLLM 0.32.0, batch 64, maximum length 1024, temperature zero and one answer token.

| Inference seed | Base | Trained |
|---|---:|---:|
| 43 | 0.64404296875 | 0.93701171875 |
| 44 | 0.64404296875 | 0.9326171875 |
| 45 | 0.64404296875 | 0.92919921875 |

A [separate comparison](tess-review/README.md#six-model-comparison) checks whether training on numerical summaries transfers to charts. It uses different fits. In the observing example we verified repeat dimming at TIC 288228837. Its source remains unresolved.

## How to reproduce

```sh
python competition/tess-review/train.py
```

Halo 1.3.0 on one Modal H100 took 3.24 minutes for training at seed 42, batch 1, four accumulation steps and one epoch. The [recipe and commands](tess-review/README.md) cover the two images. Run `python competition/tess-review/compare.py` for the paired scores or `python competition/tess-review/verify.py` for a CPU replay.

## What it builds on

[Qwen](https://huggingface.co/Qwen/Qwen3.5-4B), [Halo](https://github.com/whitecircle/halo), [TESS](https://archive.stsci.edu/missions-and-data/tess) and [ExoMiner++](https://doi.org/10.5281/zenodo.15466293). [Software, imagery and versions](submission.yaml) · [Interactive writeup](https://huggingface.co/spaces/daveytea/halo-search)

## Limits

Logistic regression led at 0.9863. On a separate 197-star test, both Qwen versions kept 31 of 33 planets, with different misses. Accepted binaries fell from 154 to 72. The model needs event times and can discard planets. The timing example follows an existing alert.

## Acknowledgment

- Rules read and accepted by: @mrdavey, 2026-12-08

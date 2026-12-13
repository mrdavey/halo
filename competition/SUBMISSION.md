# Can training on numbers help Muse read a transit chart?

## Track

- Track: `ft-meta`
- Model: `meta-models/Muse-Glimmer-30B`
- Best-use tracks: none
- Team lead: @mrdavey
- Public fork branch: `codex/muse-release` in `mrdavey/halo`

## What changed and why

A survey may have numerical measurements for training and only images for review. We tested whether a small amount of numerical supervision could help Muse recognize planet transits in charts of other stars. Halo trained a rank-64 LoRA on one B300 for four updates at seed 42, batch two, maximum length 4096. The model saw eight row presentations from an 85-row file and no training images.

## Result

Across 32 known planets and 32 eclipsing binaries, chart ROC AUC rose from **0.5479 to 0.7607**. The paired 95% bootstrap interval for the gain was +0.0810 to +0.3486. We ran one deterministic BF16 comparison at batch one. Each chart received the difference between the A and B answer logits.

| Check | Base | Tuned |
|---|---:|---:|
| Chart ROC AUC | 0.5479 | 0.7607 |
| Numerical ROC AUC | 0.5332 | 0.5000 |
| Numerical FP32 head diagnostic | 0.5293 | 0.4424 |
| Planets in 20 reviews, Muse picks the last five | 14 | 15 |
| Planets in 25 reviews, Muse picks the last five | 17 | 18 |

## How to reproduce

```sh
python competition/muse-review/train.py
```

The Halo 1.3.1 job logged 305 seconds from start to completion, including 25.81 seconds in the trainer. [Reproduction commands](muse-review/README.md) · [Interactive writeup](https://huggingface.co/spaces/daveytea/halo-muse-tess)

## What it builds on

[Meta Muse Glimmer](https://huggingface.co/meta-models/Muse-Glimmer-30B), [Halo](https://github.com/whitecircle/halo), [TESS SPOC](https://archive.stsci.edu/missions-and-data/tess), [ExoMiner++](https://doi.org/10.5281/zenodo.15466293) and our shared TESS chart pipeline. [Versions and credits](submission.yaml)

## Limits

We selected this result after comparing several models. The intervals are unadjusted. Numerical prompts produced ties after training. On the separate 197-star check, logistic regression alone kept 17 planets in 20 reviews and 20 in 25. General skills remain untested.

## Acknowledgment

- Rules read and accepted by: @mrdavey, 2026-12-08

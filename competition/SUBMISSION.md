# Four updates on numbers improve how Muse ranks transit charts

## Track

- Track: `ft-meta`
- Model: `meta-models/Muse-Glimmer-30B`
- Best-use tracks: none
- Team lead: @mrdavey
- Branch of the public fork that holds the final code: `codex/muse-release` in `mrdavey/halo`

## What changed and why

A survey may have numerical measurements for training and only images for review. We tested whether a small amount of numerical supervision could help Muse recognize planet transits in charts of other stars. Halo trained a rank-64 LoRA on one B300 for four updates at seed 42, batch two, maximum length 4096. The model saw eight row presentations from an 85-row file and no training images.

## Result

Across 32 known planets and 32 eclipsing binaries, Muse ranked the planet higher in **666 of 1,024 chart comparisons**, up from 411. Counting ties as half, chart ROC AUC rose from **0.5479 to 0.7573**. The paired 95% bootstrap interval for the gain was +0.0742 to +0.3501. We ran the released BF16 scorer at batch one in six fresh processes on a B300. Seeds 43, 44 and 45 agreed for both arms. Each used the same stars and fitted adapter. The original exploratory run was 0.5479 to 0.7607. Each chart received the difference between the A and B answer logits.

| Check | Base | Tuned |
|---|---:|---:|
| Mean chart ROC AUC | 0.5479 | 0.7573 |
| Numerical ROC AUC | 0.5332 | 0.5000 |
| Numerical FP32 head diagnostic | 0.5293 | 0.4424 |
| Planets in 20 reviews, Muse picks the last five | 14 | 15 |
| Planets in 25 reviews, Muse picks the last five | 17 | 18 |

## How to reproduce

```sh
python competition/muse-review/train.py
```

The Halo 1.3.1 job on one Modal B300 logged 305 seconds from start to completion, including 25.81 seconds in the trainer. [Reproduction commands](muse-review/README.md) · [Interactive writeup](https://huggingface.co/spaces/daveytea/halo-muse-tess)

## What it builds on

[Meta Muse Glimmer](https://huggingface.co/meta-models/Muse-Glimmer-30B), [Halo](https://github.com/whitecircle/halo), [TESS SPOC](https://archive.stsci.edu/missions-and-data/tess), [ExoMiner++](https://doi.org/10.5281/zenodo.15466293) and our shared TESS chart pipeline. [Versions and credits](submission.yaml)

[Muse on X](https://x.com/daveytea/status/2132270603185123447) · [Sanitised Codex sessions](halo-muse-trajectories.tar.gz)

The selected sessions cover the first brief, the shared benchmark, model selection and paired reruns. The original cloud training conversation was unavailable. See the [training record](muse-review/evidence/training.json).

## Limits

We selected this result after comparing several models. The intervals are unadjusted. Numerical prompts produced ties after training. On the separate 197-star check, logistic regression alone kept 17 planets in 20 reviews and 20 in 25. General skills remain untested.

## Acknowledgment

- Rules read and accepted by: @mrdavey, 2026-12-08

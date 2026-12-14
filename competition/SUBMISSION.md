# Qwen flags 53% fewer false alarms in TESS transit review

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

On 197 other stars, Qwen flagged **53% fewer eclipsing binaries** (154 to 72) while keeping 31 of 33 known planets in both runs. That left 103 stars to review instead of 185, a 44% reduction. The two lists missed different planets.

In a [separate follow-up study](https://mrdavey.github.io/halo/qwen/#tic-288228837), we used nine dips from an existing TESS alert near TIC 288228837 to forecast ten windows in a visit two years later. All ten showed a dip. We published [30 observing windows](https://mrdavey.github.io/halo/qwen/tic-288228837-observer.html) for identifying the source.

## How to reproduce

```sh
python competition/tess-review/train.py
```

Halo 1.3.0 on one Modal H100 took 3.24 minutes for training at seed 42, batch 1, four accumulation steps and one epoch. The [TileLang setup, recipe and commands](tess-review/README.md) cover the two images. Run `python competition/tess-review/compare.py` for the paired scores or `python competition/tess-review/verify.py` for a CPU replay.

## What it builds on

[Qwen](https://huggingface.co/Qwen/Qwen3.5-4B), [Halo](https://github.com/whitecircle/halo), [TESS](https://archive.stsci.edu/missions-and-data/tess) and [ExoMiner++](https://doi.org/10.5281/zenodo.15466293). [Software, imagery and versions](submission.yaml) · [Interactive writeup](https://huggingface.co/spaces/daveytea/halo-search)

[X thread](https://x.com/daveytea/status/2132270528451002765) · [Sanitised Codex sessions](halo-qwen-trajectories.tar.gz)

The selected sessions cover the first brief, benchmark design, Qwen training, the separate TIC follow-up and verification.

## Limits

Logistic regression ranked highest at 0.9863. With 20 reviews, it and the Qwen-assisted list each kept 17 planets. Qwen needs supplied event times. The TIC forecast used a separate source model and timing fit. The source remains unresolved.

## Acknowledgment

- Rules read and accepted by: @mrdavey, 2026-12-08

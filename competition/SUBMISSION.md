# Reviewing TESS transits with Qwen3.5-4B

**Track** Hugging Face post-training (`ft-hf`), with Modal for training and evaluation.

**Team lead** @mrdavey (solo)

**Intended public branch** `mrdavey/halo` → `codex/qwen4b-release`

**Status** Private release candidate.

Eclipsing binaries can mimic transiting planets. We used Halo to train a rank-16 LoRA adapter to read two visits of TESS photometry at a supplied orbit. One H100 trained on 408 charts from 102 stars in 194 seconds. We reserved another 34 stars for monitoring and 64 previously unseen stars for a blind comparison.

Across three inference seeds, mean ROC AUC was **0.9329 for the adapter, 0.6440 for untuned Qwen and 0.9863 for the numerical reviewer**. The trained-minus-base difference was 0.2889 with a recorded 95% interval of 0.1646–0.4178. On a separate weaker-signal sample, base and adapter each retained 31 of 33 planets. The number of retained binaries fell from 154 to 72 out of 164. The numerical reviewer retained 32 planets and 40 binaries. The model is advisory.

**Platforms used.** Modal ran Halo training and vLLM inference. The original training job cost $0.2491. The three-seed evaluation cost $0.3866. Hugging Face supplied the Qwen base model and Datasets library.

[Reproduction commands](tess-review/README.md) · [Measured results](tess-review/evidence/results.json) · [Writeup and independent timing case study](tess-review/showcase/index.html) · [Manifest and third-party credits](submission.yaml)

## Acknowledgment

- Rules read and accepted by: @mrdavey, 2026-12-08

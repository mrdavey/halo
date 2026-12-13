---
title: Halo Search • Qwen and TESS
emoji: 🔭
colorFrom: indigo
colorTo: green
sdk: static
app_file: index.html
license: apache-2.0
models:
- Qwen/Qwen3.5-4B
- daveytea/halo-tess-qwen35-4b
datasets:
- daveytea/halo-tess-review
---
# Halo Search

Team lead: @mrdavey

Interactive writeup for the White Circle Halo Competition, Hugging Face post-training and Modal. We trained Qwen3.5-4B with Halo to review two TESS visits at known event times. This static Space explores measured scores and separate telescope follow-up. All interactive figures run locally. The transit simulator and image-resolution diagram are illustrative.

[Code and reproduction](https://github.com/mrdavey/halo/tree/codex/qwen4b-release/competition/tess-review) · [Adapter](https://huggingface.co/daveytea/halo-tess-qwen35-4b) · [Data](https://huggingface.co/datasets/daveytea/halo-tess-review)

[Two illustrative inputs](https://huggingface.co/datasets/daveytea/halo-tess-review/tree/main/transfer) use TESS SPOC data from MAST and labels and orbits adapted from Martinho et al., [ExoMiner++ v1.0.0](https://doi.org/10.5281/zenodo.15466293) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [observer’s guide](tic-288228837-observer.html) credits the separate QLP, Gaia and Pan-STARRS1 observations. The original forecast and the later joint scheduling fit have different roles.

Original materials use Apache-2.0. Three.js 0.160.1 uses MIT. DM Sans and Instrument Serif from Fontsource 5.3.1 use the SIL Open Font License. Their notices accompany the assets. Third-party materials retain their terms.

[Six-model comparison](comparison.html) · [TIC 288228837](index.html#tic-288228837) · [Plan an observation](index.html#where-next)

[Scores and model revisions](https://github.com/mrdavey/halo/blob/codex/qwen4b-release/competition/tess-review/evidence/comparison.json) include the unsuccessful comparisons. The candidate study verified repeat dimming in ten forecast windows. Its source and planetary nature remain unresolved.

[Verify the published numbers](https://github.com/mrdavey/halo/tree/halo-showcase-pages/verify) · [Separate Muse study](https://mrdavey.github.io/halo/muse/)

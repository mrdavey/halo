---
title: How Muse reads a transit
emoji: 🔭
colorFrom: indigo
colorTo: blue
sdk: static
app_file: index.html
license: apache-2.0
models:
- meta-models/Muse-Glimmer-30B
- daveytea/halo-muse-glimmer-tess
datasets:
- daveytea/halo-muse-tess
---
# How Muse reads a transit

Team lead: @mrdavey

Interactive writeup for the White Circle Halo Competition, Meta post-training track. We trained Muse Glimmer 30B with Halo on numerical summaries of TESS observations. Explore all 1,024 planet–binary comparisons on the same stars in two input formats.

[Code and evidence](https://github.com/mrdavey/halo/tree/codex/muse-release/competition/muse-review) · [Adapter](https://huggingface.co/daveytea/halo-muse-glimmer-tess) · [Dataset and attribution](https://huggingface.co/datasets/daveytea/halo-muse-tess)

The visual uses archived scores. No inference runs in the browser. Original code uses Apache-2.0. DM Sans and Instrument Serif are bundled with their SIL Open Font License notices. Source labels and periods are adapted from Martinho et al., [ExoMiner++ v1.0.0](https://doi.org/10.5281/zenodo.15466293), CC BY 4.0.

[Independent score replay](https://github.com/mrdavey/halo/tree/halo-showcase-pages/verify) · [Companion Qwen study](https://mrdavey.github.io/halo/qwen/)

The two example charts are the first matched pair, views 0009 and 0000. They show how a tied pair changed rank after training.

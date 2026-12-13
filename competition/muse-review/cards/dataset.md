---
license:
- apache-2.0
- cc-by-4.0
pretty_name: TESS measurements and transit charts for Muse
tags: [astronomy, tess, multimodal, halo]
configs:
- config_name: numerical-training
  data_files:
  - split: train
    path: train.jsonl
- config_name: numerical-control
  data_files:
  - split: test
    path: numbers.jsonl
---
# TESS measurements and transit charts

For the White Circle Halo Competition, @mrdavey trained a [Muse Glimmer adapter](https://huggingface.co/daveytea/halo-muse-glimmer-tess) with Halo 1.3.1 using the numerical training rows only.

[Generator and exact products](https://github.com/mrdavey/halo/tree/codex/muse-release/competition/muse-review) · [Writeup](https://huggingface.co/spaces/daveytea/halo-muse-tess)

| Input | Stars | Purpose |
|---|---:|---|
| `train.jsonl` | 68 | 85 conversations, including 17 repeated hard examples. Four updates at batch two consumed eight row presentations. |
| `numbers.jsonl` | 64 | One anonymous prompt per separate test star, using 14 brightness and timing measurements |
| `panel/` | Same 64 | 64 PNG charts, question and manifest with image hashes and labels |

The clock is supplied. A means planet and B means eclipsing binary. We matched 32 planet–binary pairs on event strength, period and duration. The two evaluation formats reuse the same stars. This balanced archival sample cannot estimate sky prevalence. No generated labels or model-generated data were used.

We detrended [NASA TESS two-minute SPOC observations at MAST](https://archive.stsci.edu/missions-and-data/tess) from two visits per star. Features describe primary depth, repeat strength, alternating dips, secondary eclipses and cross-visit consistency. The original training split and repetitions are frozen in `sources.json`. Use the release generator to check the 264 observation digests and reproduce the inputs.

Labels and orbital parameters are adapted from Martinho et al., [ExoMiner++ v1.0.0](https://doi.org/10.5281/zenodo.15466293) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We selected systems, anonymized them and converted their classes to A and B. Original separable materials use Apache-2.0.

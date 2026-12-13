---
license:
- apache-2.0
- cc-by-4.0
pretty_name: TESS transit review
tags: [astronomy, tess, multimodal, halo]
---
# TESS charts for transit review

For the **White Circle Halo Competition**, @mrdavey trained [a Qwen3.5-4B adapter](https://huggingface.co/daveytea/halo-tess-qwen35-4b) with Halo 1.3.0 to tell planets from eclipsing binaries at supplied event times.

[Writeup](https://huggingface.co/spaces/daveytea/halo-search) · [Source lists, renderer, evaluator and provenance](https://github.com/mrdavey/halo/tree/codex/qwen4b-release/competition/tess-review)

| Directory | Stars | Charts | Use |
|---|---:|---:|---|
| `training/train` | 102 | 408 | One original chart and three transformations per star |
| `training/test` | 34 | 34 | Monitoring and cutoff calibration only |
| `panel` | 64 | 64 | Independent primary evaluation on 32 matched pairs |
| `transfer` | 197 | 197 | Separate diagnostic on 33 known planets and 164 binaries |

Each star contributes two TESS visits to one split only. The primary comparison includes every pair that met the coverage, strength, period and duration requirements of the reserved sample. The transfer set uses stars with at least six catalogued visits, again showing only two. These are selected examples with supplied orbits. They do not reflect the frequency of planets in an untargeted survey. Contamination, erroneous labels and timing errors remain possible.

## Use

The `training` directory is a Hugging Face DatasetDict saved with Datasets 5.0.1. Download the snapshot and open it locally with `datasets.load_from_disk("training")` from the snapshot root. Rows contain `images` and `texts` with user and assistant turns. Seed 42 fixed row order. We swapped the visit colors and reflected orbital phase to generate the training views. No language model generated labels or charts.

Each evaluation directory contains anonymous PNGs, `prompt.txt` and `manifest.json`. Only the prompt and pixels go into inference. The manifest provides SHA-256 digests and labels for grading. A denotes a catalogued planet and B an eclipsing binary. Score log P(A) minus log P(B). Compare every planet against every binary for primary ROC AUC and give ties half credit. Keep both evaluation sets out of fitting, cutoff selection and checkpoint selection.

## Attribution

NASA’s [TESS](https://archive.stsci.edu/missions-and-data/tess) mission supplied the two-minute SPOC light curves via MAST. The source files, sectors and SHA-256 values are recorded in the fork. We filtered quality flags, detrended flux, folded the visits, compared odd and even events and scanned for secondary eclipses. No raw FITS files are distributed here.

Catalog labels and orbital parameters are selected and transformed from Miguel Martinho et al., [ExoMiner++ v1.0.0](https://doi.org/10.5281/zenodo.15466293), under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Original separable materials use Apache-2.0. Third-party materials retain their terms.

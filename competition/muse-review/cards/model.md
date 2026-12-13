---
license: apache-2.0
base_model: meta-models/Muse-Glimmer-30B
base_model_relation: adapter
library_name: peft
pipeline_tag: image-text-to-text
datasets:
- daveytea/halo-muse-tess
tags: [halo, astronomy, tess, lora]
---
# Muse Glimmer for TESS transit review

For the White Circle Halo Competition, @mrdavey used Halo 1.3.1 to fine-tune [Meta Muse Glimmer 30B](https://huggingface.co/meta-models/Muse-Glimmer-30B/tree/1297fd7dfeac4598948a5d15886968435c81c2b7) on numerical descriptions of known transits. This repository contains a PEFT LoRA adapter. It requires the matching base model.

[Interactive results](https://huggingface.co/spaces/daveytea/halo-muse-tess) · [Dataset](https://huggingface.co/datasets/daveytea/halo-muse-tess) · [Code and recipe](https://github.com/mrdavey/halo/tree/codex/muse-release/competition/muse-review)

One B300 ran four supervised updates at seed 42 with rank 64, alpha 128, learning rate 0.0001, batch size two, no packing and length limit 4096. The model saw eight examples from an 85-row training file and no transit images. The trainer reported 25.81 seconds within the 305-second logged job.

| Inputs on 64 held-out stars | Base ROC AUC | Adapter ROC AUC |
|---|---:|---:|
| Charts, mean of three seeds | 0.5479 | 0.7573 |
| Numbers | 0.5332 | 0.5000 |

The release scorer gave identical chart margins in three independent executions per model on one B300 with seeds 43, 44 and 45. These repeat the same 64 stars. The original exploratory chart run scored 0.5479 and 0.7607. The numerical control used one pass. Rank by A minus B logit at the first answer token. The chart gain has a paired 95% bootstrap interval of +0.0742 to +0.3501. We selected this analysis after looking at several models. On numerical prompts all tuned scores tied. On 197 other stars the numerical classifier alone kept more planets in 20 reviews. General capabilities are untested. Use for research at supplied event times only. Human follow-up is essential.

From the submission branch in the Halo Blackwell image, run

```sh
python competition/muse-review/score.py daveytea/halo-muse-glimmer-tess 43
```

The adapter and base model use Apache-2.0. See the [dataset card](https://huggingface.co/datasets/daveytea/halo-muse-tess) for catalog credits.

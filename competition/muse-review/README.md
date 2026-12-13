# Muse Glimmer and TESS charts

[Entry](../SUBMISSION.md) · [Writeup](https://huggingface.co/spaces/daveytea/halo-muse-tess) · [Adapter](cards/model.md) · [Dataset](cards/dataset.md)

## Replay without a GPU

From the fork root with Python 3.12 and NumPy, run

```sh
python competition/muse-review/comparison.py
python -m unittest discover -s competition/muse-review
```

[Saved scores](evidence/comparison.json) include both arms on numerical prompts and charts, original input hashes, a precision diagnostic and the 197-star follow-up queues. [Grading](evidence/graded.json) includes unrounded results. One known planet ranks against every binary. Ties count half. The interval uses 10,000 paired draws of 32 full pairs at seed 1081. This measures uncertainty over these stars conditional on one fit. The same archived stars appeared in our other TESS study. We compared six models on numbers and four on charts before highlighting Muse. No multiplicity correction was applied.

## Reproduce the model comparison

Use the organizer’s `public.ecr.aws/whitecircle/halo:blackwell-1.3.1` image on one B300. Work from the submitted fork root with the checkout on `PYTHONPATH`. The original configuration used seed 42 and the stock Muse reasoning template. [train.py](train.py) verifies the registered data and substitutes local input and output paths in the [recipe](train.yaml). The original log spans 19:46:27–19:51:32 UTC on 12 December 2026. Only 25.81 seconds were in the training loop. No model generated the inputs.

```sh
export PYTHONPATH="$PWD"
python competition/muse-review/train.py
python competition/muse-review/score.py meta-models/Muse-Glimmer-30B 43
python competition/muse-review/score.py daveytea/halo-muse-glimmer-tess 43
```

Repeat both commands with seeds 44 and 45. All three measured chart runs in [the release evidence](evidence/chart-repeats.json) scored 0.5479 and 0.7573. The original single exploratory pass scored 0.5479 and 0.7607. The three release runs used fresh processes with one frozen adapter and the same 64 stars. Resample whole star pairs together, without tripling the sample size. Each command accepts a model and seed. The released adapter can also be called `tuned`. To score a newly trained checkpoint, run `python competition/muse-review/score.py tuned 43 --retrained /path/to/checkpoint-4`. Both arms use the same processor, BF16 and one chart at a time. The two possible answers locate the first differing token. We cut both answers from the context and score A minus B using the native output logits. There is no label or identifier in the prompt.

[hub.json](hub.json) selects immutable public revisions. For local exports pass `--training /path/to/train.jsonl` to the trainer and a local adapter path plus `--panel /path/to/panel` to the scorer. For numerical inputs add `--numbers` and pass the **parent** containing `numbers.jsonl` instead. That control uses the stock Jinja text template. It tied at native precision. A separate diagnostic reprojected the final hidden states through the output head in FP32. Its saved margins measure a different operation and do not replace either native score.

Use `--fresh --panel DIRECTORY` for independent chart examples. Provide the original `prompt.txt`, distinct `view-NNNN.png` images and a `manifest.json` with the same records and labels structure. Retain the original A and B meanings. Each prediction sees only its chart and the fixed question.

## Rebuild from public observations

```sh
python3.12 -m venv .venv
. .venv/bin/activate
pip install -r competition/muse-review/requirements-data.txt
if [ "$(uname -s)" = Linux ]; then
  bash competition/muse-review/linux_png.sh
  export LD_LIBRARY_PATH="$PWD/competition/.cache/halo-png/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
python competition/muse-review/build.py --output muse-data
```

The generator checks 264 products, 68 training stars and 64 separate test stars. [sources.json](sources.json) freezes the original order and repeats. The historical training procedure emphasized missed or low-ranked planets and accepted or high-ranked binaries using training-only out-of-fold numerical predictions. Seventeen of 68 hosts appear twice in the input file. Only four batches of two presentations ran. The test pairs match on period, duration and event strength. The build verifies every evaluation image and both JSONL files against the original hashes.

The additional queue check keeps the top 15 or 20 logistic picks and ranks the remainder by the specified method for five more slots. The saved tie order sorts SHA-256 hashes of `qwen-queue-v1/<registered-source-id>`. These scores are for a different archival sample. They test follow-up priorities at supplied times. They cannot establish new planets.

Original separable code and adapter use [Apache-2.0](../../APACHE-2.0.txt). Halo retains its [license](../../LICENSE). Adapted ExoMiner++ v1.0.0 labels and orbits retain [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [credits](../submission.yaml).

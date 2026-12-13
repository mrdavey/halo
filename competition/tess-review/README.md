# TESS transit review with Qwen3.5-4B

At a supplied orbit, the Halo adapter ranked planets above binaries more often than untuned Qwen. A numerical classifier still performed best. Use the chart reader as a second opinion. It can miss genuine planets.

[Submission](../SUBMISSION.md) · [Writeup](https://huggingface.co/spaces/daveytea/halo-search) · [Adapter](https://huggingface.co/daveytea/halo-tess-qwen35-4b) · [Dataset](https://huggingface.co/datasets/daveytea/halo-tess-review)

## Regrade the evidence on CPU

Run from the fork root. The first command needs only Python. The second also checks the paired interval using NumPy.

```sh
python3 competition/tess-review/verify.py
python3 competition/tess-review/verify.py --interval
```

These commands read 384 saved primary predictions and 394 transfer predictions. They check the image identifiers, answer logs and inference code, then recompute the scores, calibrated counts and equal-budget comparisons. Add `--adapter DIRECTORY` to check the released weights and PEFT configuration. The commands do no inference.

| Comparison | Base Qwen | Halo LoRA | Logistic regression |
|---|---:|---:|---:|
| Mean ROC AUC, 32 matched pairs | 0.6440 | 0.9329 | 0.9863 |
| Planets retained out of 32 | 30 | 29 | 32 |
| Binaries passed out of 32 | 29 | 11 | 6 |
| Planets retained out of 33 on transfer | 31 | 31 | 32 |
| Binaries passed out of 164 on transfer | 154 | 72 | 40 |

One adapter trained at seed 42. Each inference seed used identical chart bytes and prompts for both arms. We give half credit for ties across all 1,024 planet–binary comparisons. The paired gain was 0.2889 with a 95% interval of 0.1646 to 0.4178. The bootstrap reused the same 10,000 draws of complete pairs across inference seeds and reviewers, with seed 1081. It measures variation across stars conditional on this fit. The equal-weight blend of calibrated ranks scored 0.9761, below logistic regression.

Thresholds used the 16th highest score among 17 calibration planets. The separate transfer sample used seed 43. Two planets passed only base Qwen and two passed only the adapter. We also tested an exploratory policy of keeping the first 15 numerical picks and offering the last five slots to Qwen. Both lists contained 17 planets out of 20. At 25 reviews both found 20. See the [two real examples](showcase/index.html#review-budget) and [transfer evidence](evidence/transfer.json). No discovery claim follows from these tests.

## Independent execution check

We requested an H100 for a fresh run. Modal assigned an H200. The same weights, prompts, image digests and paired scorer gave 0.6440 → 0.9341 for the three-seed mean. On transfer, both kept 31 planets. Binary acceptances fell from 154 to 71. The primary H100 measurements stand as originally recorded. See the [second run](evidence/recheck.json) for all four comparisons.

## Train on one H100

Start in the stock `public.ecr.aws/whitecircle/halo:hopper-1.3.0` image on one H100. Install the same TileLang version used on Modal in the running container. Mount this checkout at `/workspace`, use that working directory and supply a writable scratch volume. The training command retrieves only the registered training and monitoring shards and verifies their hashes. It runs `python scripts/training/sft.py` with the [recipe](train.yaml), changing only input and output paths. The recorded 194.35 seconds measure the training subprocess excluding staging.

```sh
export PYTHONPATH="$PWD"
python3 -m pip install tilelang==0.1.16
python competition/tess-review/train.py
```

Use `--training /path/to/training` for a local dataset and `--output /scratch/new-run` to retain a specific run. By default the command prints a new temporary output path. The adapter is under `adapter/checkpoint-102`. Score a retrained adapter by its local directory. New training can change weights and rankings. The paired replay below verifies the original checkpoint.

## Evaluate with vLLM

Use one H100 in `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` with the submission mounted at `/workspace`. Run these commands from there. Each command starts its own vLLM engine in the evaluation image. No server URL or secret is required. [hub.json](hub.json) selects the model and data revisions. Downloads require full commit IDs and use anonymous access. Local paths work independently of the Hub.

```sh
python competition/tess-review/compare.py
python competition/tess-review/score.py Qwen/Qwen3.5-4B 43
python competition/tess-review/score.py daveytea/halo-tess-qwen35-4b 43
```

The first command runs the original paired comparison over seeds 43, 44 and 45 in separate processes. The single-model command takes the model and seed as positional arguments. Use the base ID above, the submitted adapter ID, `tuned` or a local adapter directory. Repeat for seeds 44 and 45. Add `--transfer` at seed 43 for the weaker-signal set. Use `--panel /path/to/panel` or `--panel /path/to/transfer` to read the corresponding local data. Use `--output /scratch/new.json` to save per-chart results. For an offline input selection, pass both `--adapter DIRECTORY` and `--panel DIRECTORY` to `compare.py`. The pinned base model must still be available.

Only anonymous pixels and the fixed prompt reach the model. Both arms use one token at temperature zero, maximum length 1024, batch size up to 64, eager mode and the same pinned processor. The rank score is log P(A) minus log P(B). Each run prints ROC AUC and counts at the fixed thresholds. [The original engine](vllm_score.py) is hash-checked. The evaluator passes the 4B model and revision explicitly.

For a new labeled panel, render independent stars with [charts.py](charts.py) and the same two-visit measurements. Use new PNGs, the same prompt and the structure of [panel.json](evidence/panel.json) with new case IDs, digests and labels. Name each image `view-NNNN.png`. Supply both classes, A for planets and B for eclipsing binaries. Keep the original engine and prompt hashes. Run the same scorer on each arm with a matching integer seed of your choice.

```sh
python competition/tess-review/score.py Qwen/Qwen3.5-4B 99 --fresh --panel /scratch/fresh --output /scratch/base.json
python competition/tess-review/score.py tuned 99 --fresh --panel /scratch/fresh --output /scratch/trained.json
```

Fresh mode rejects duplicate images and exact copies from either evaluation panel. Check star identities against the source lists separately. A new rendering can have a different hash for the same star. Keep new tests separate from the registered scores.

## Rebuild data from public observations

Use Python 3.12 and the [pinned dependencies](requirements-data.txt). On Linux follow the two encoder steps before starting Python. The original PNG encoder matters for byte-identical hashes. The Hub files are already rendered.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
pip install -r competition/tess-review/requirements-data.txt
if [ "$(uname -s)" = Linux ]; then
  bash competition/tess-review/linux_png.sh
  export LD_LIBRARY_PATH="$PWD/competition/.cache/halo-png/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
python competition/tess-review/build.py --output release-data
python -m unittest discover -s competition/tess-review -p 'test_*.py'
```

The generator verifies 794 public FITS products, star and sector identities, refits the 14-feature logistic control on training stars, and checks both Arrow hashes, 261 evaluation chart hashes and numerical predictions. It requires an unused destination. Optional `--measurements DIRECTORY` uses original hash-checked caches named `fair.json.gz`, `stride.json.gz` and `transfer.json.gz`.

- [Primary inputs](sources.json) include 51 training pairs, 17 monitoring pairs and 32 independent pairs. The first member of each pair is the planet. The same order applies to [calibration scores](evidence/calibration.json). All views stay with one star. We matched measured strength, period and duration within factors 1.5, 2.5 and 2 respectively on the primary test.
- [Transfer inputs](transfer-sources.json) give the 197 other stars with measurements. The diagnostic used two visits per star from longer observing histories. In each panel, sort source keys and number views from zero. [Dataset layout](cards/training.md) describes each directory.
- The catalog supplies period, epoch, duration and class. We detrend quality-zero two-minute flux, compare odd and even events and scan for a second eclipse. Swapping visit colors and reflecting phase gives four training views per star. No model generated the data.

## Modal and provenance

The original Modal jobs used one H100. [Training](evidence/training.json), [paired evaluation](evidence/evaluation-runtime.json), [transfer](evidence/transfer-runtime.json) and [posted USD charges](evidence/charges.json) identify the measured runs. For a separate paid rerun, use Modal 1.7.0 and a prepared local dataset. `HALO_RELEASE_DATA` selects the export directory and `HALO_RELEASE_VOLUME` selects the volume. Use the printed checkpoint path for a retrained adapter.

```sh
modal run competition/tess-review/modal_entry.py --action train
modal run competition/tess-review/modal_entry.py --action score --model Qwen/Qwen3.5-4B --seed 43 --output /tmp/base-43.json
```

The [model card](cards/model.md), [dataset card](cards/training.md) and [manifest](../submission.yaml) identify third-party material. Original separable code and charts use [Apache-2.0](../../APACHE-2.0.txt). The base model license applies to the adapter. Halo retains its [own license](../../LICENSE). Adapted ExoMiner++ v1.0.0 labels and orbital parameters retain [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [static Space](showcase/README.md) includes a separate observing example from an earlier TESS alert.

## Six-model comparison

[Explore the comparison appendix](showcase/comparison.html) · [Public score replay](https://github.com/mrdavey/halo/tree/halo-showcase-pages/verify)

Run `python competition/tess-review/comparison.py` with NumPy to regrade the [archived margins and model revisions](evidence/comparison.json). [Exact results](evidence/graded.json) include every measured arm. Each frozen pilot used the same 85-row input file from 68 hosts and four Halo updates. Packing and batch sizes differed. Qwen completed one unpacked pass. Muse consumed eight row presentations. These are exploratory comparisons across training recipes, with no adjustment for examining multiple models.

We scored six numerical pilots on 14 measurements per star, then showed four image-capable models the original 64 charts. We verified the exact prompts and image digests against this release. The two text-only families have no chart results. Mistral training did not produce a scoreable checkpoint. GPT-OSS showed the largest numerical lift, but its interval included zero. Muse gained on charts and tied all numerical prompts after training. The FP32 head diagnostic also regressed. The separate Muse study uses the same labels, matched pairs and evaluation definitions.

For the 197-star study, the first 15 or 20 slots stay numerical. Rank the remaining stars by each method, break ties by the frozen SHA-256 order of `qwen-queue-v1/<registered-source-id>` and add five. The archived Qwen arm uses the chart-trained adapter at seed 43. Muse and Inkling use the numerical pilots on chart inputs. For the 25-slot consensus we averaged their three percentile ranks over remaining hosts. No hybrid improved on the numerical yield. The [observer's guide](showcase/tic-288228837-observer.html) follows a different question using source ranking, an early timing forecast and later telescope data. Its 30 planning windows use the joint timing fit.

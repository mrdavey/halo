# Verify the Halo Search results

The [replay](replay.py) uses anonymous scores from completed evaluations. It runs on CPU without network access. To check the published numbers, use Python 3.10 or newer from the root of the `halo-showcase-pages` branch.

```sh
python3 verify/replay.py
python3 -m unittest discover -s verify
```

For the paired 95% intervals, install NumPy in your own Python environment. The original measurements used Python 3.12 and NumPy 2.5.5.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install numpy==2.5.5
python verify/replay.py --intervals
```

## What each file contains

- [Qwen scores](qwen/scores.json) contain base, tuned, logistic regression and blended scores for each of three inference seeds. The primary test has 32 planet–binary pairs. Each arm lists the planet first in each pair. All 32 planets are compared with all 32 binaries. Count one for a win and half for a tie. Average the three ROC areas. Expect **0.6440 → 0.9329**.
- [Muse scores](muse/scores.json) use the same pair order. The first pilot gave **0.5479 → 0.7607** on charts and **0.5332 → 0.5000** on numbers. The [release checks](muse/repeats.json) gave **0.5479 → 0.7573** at each of seeds 43, 44 and 45 on one B300. Each seed used separate base and adapter processes. The interval resamples 32 pairs once across seeds. The grid uses the new measurements and the appendix keeps the pilot. The FP32 diagnostic is separate.
- [Other numerical pilots](other-pilots.json) provide the other five models used in the [comparison appendix](https://mrdavey.github.io/halo/qwen/comparison.html). The four-update Qwen pilot differs from the main 102-update chart model.
- [Queue scores](queues.json) cover 197 different stars. A means a planet, B means a binary. Rows are in the original tie order. With the [fixed Qwen thresholds](qwen/cutoffs.json), count scores at or above each cutoff. For the equal-budget check, reserve the first 15 or 20 numerical picks and let each arm fill five remaining slots. The 25-slot consensus averages rank percentiles across the remaining stars.
- [Predicted windows and measurements](../qwen/tic-288228837.csv) cover the ten events used to check TIC 288228837. The overview bars use the first depth column in event order. A value of 10,000 parts per million is a drop of 1%. The [planning calendar](../qwen/tic-288228837-calendar.csv) uses both visits. Original public FITS products and the timing assumptions appear in the [observer’s guide](https://mrdavey.github.io/halo/qwen/tic-288228837-observer.html#evidence).

The replay evaluates saved predictions. To try your own model, score the same labeled inputs, preserve the ordering in a separate local copy and compare rankings. The comparison answers how well a model distinguishes known planets and eclipsing binaries given event times. It cannot validate a new planet.

## Modal

[Qwen settings](qwen/train.yaml) use Halo 1.3.0 on one H100 with TileLang 0.1.16. One epoch covered 408 training charts. A shared volume let two evaluation jobs use the same checkpoint. See the [three job charges](qwen/charges.json). [Muse settings](muse/train.yaml) use Halo 1.3.1 on one B300 for four updates with two numerical examples per batch. Input and output paths are relative examples. These settings describe the fits. Running a new fit requires the corresponding training data, stock [Halo](https://github.com/whitecircle/halo/tree/competition) image and GPU.

[Qwen3.5-4B revision](https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a) · [Muse Glimmer 30B revision](https://huggingface.co/meta-models/Muse-Glimmer-30B/tree/1297fd7dfeac4598948a5d15886968435c81c2b7) · [NASA TESS SPOC data](https://archive.stsci.edu/missions-and-data/tess) · [ExoMiner++ v1.0.0](https://doi.org/10.5281/zenodo.15466293)

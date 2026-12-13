"""Recalculate the published TESS results using the Python standard library."""

import json
import math
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).parent


def read(name):
    return json.loads((ROOT / name).read_text())


def auc(values):
    if len(values) != 64 or not all(map(math.isfinite, values)):
        raise ValueError("Expected 32 complete pairs")
    return mean((p > b) + 0.5 * (p == b) for p in values[::2] for b in values[1::2])


def queue(data, keep):
    labels, scores = data["labels"], data["scores"]
    ids = range(len(labels))
    if labels.count("A") != 33 or labels.count("B") != 164:
        raise ValueError("Unexpected transfer panel")
    for row in scores.values():
        if len(row) != len(labels) or not all(map(math.isfinite, row)):
            raise ValueError("Missing review scores")
    # Python's stable sort preserves the original tie order in the input.
    first = sorted(ids, key=lambda i: -scores["logistic"][i])[:keep]
    rest = [i for i in ids if i not in first]
    methods = {
        k: scores[k]
        for k in ("logistic", "qwen-chart", "trained-muse", "trained-inkling")
    }
    if keep == 20:
        arms = [scores[k] for k in ("qwen-chart", "trained-muse", "trained-inkling")]
        methods["consensus"] = {
            i: sum((x[i] > x[j]) + 0.5 * (x[i] == x[j]) for x in arms for j in rest)
            for i in rest
        }
    return {
        k: sum(labels[i] == "A" for i in first + sorted(rest, key=lambda i: -x[i])[:5])
        for k, x in methods.items()
    }


def results():
    primary = read("qwen/scores.json")
    repeats = read("muse/repeats.json")
    if set(repeats) != {"43", "44", "45"}:
        raise ValueError("Expected all three chart evaluation seeds")
    m = read("muse/scores.json")
    panels = read("other-pilots.json")
    for mode, arms in m.items():
        panels[mode]["muse"] = arms
    budget = read("queues.json")
    thresholds = read("qwen/cutoffs.json")
    accepted = {}
    for name, alias in [
        ("base", "base-qwen"),
        ("trained", "qwen-chart"),
        ("logistic", "logistic"),
    ]:
        accepted[name] = {
            label: sum(
                y == label and x >= thresholds[name]
                for x, y in zip(budget["scores"][alias], budget["labels"], strict=True)
            )
            for label in ("A", "B")
        }
    return {
        "Muse chart mean AUC": {
            arm: mean(auc(run[arm]) for run in repeats.values())
            for arm in ("base", "trained")
        },
        "Qwen mean AUC": {
            name: mean(auc(run[name]) for run in primary.values())
            for name in ("base", "trained", "logistic", "blend")
        },
        "197 stars, A planet and B binary retained": accepted,
        "planet counts": {n: queue(budget, n - 5) for n in (20, 25)},
        "four-update pilots": {
            mode: {
                model: {arm: auc(x) for arm, x in scores.items()}
                for model, scores in models.items()
            }
            for mode, models in panels.items()
        },
    }


def intervals():
    """Optional bootstrap using the same NumPy draws for all arms and matched pairs."""
    import numpy as np

    draws = np.random.default_rng(1081).integers(0, 32, (10000, 32))

    def sample(x):
        y = np.array(x)
        diff = y[::2, None] - y[1::2]
        score = (diff > 0) + 0.5 * (diff == 0)
        return np.concatenate(
            [
                score[i[:, None], i[:, :, None]].mean((1, 2))
                for i in np.array_split(draws, 25)
            ]
        )

    def delta(row):
        return sample(row["trained"]) - sample(row["base"])

    primary = read("qwen/scores.json")
    diffs = {"qwen-chart": np.mean([delta(row) for row in primary.values()], axis=0)}
    diffs["muse-release"] = np.mean(
        [delta(row) for row in read("muse/repeats.json").values()], axis=0
    )
    for mode, row in read("muse/scores.json").items():
        diffs["muse-" + mode] = delta(row)
    for mode, models in read("other-pilots.json").items():
        for name, row in models.items():
            diffs[name + "-" + mode] = delta(row)
    return {name: np.quantile(x, [0.025, 0.975]).tolist() for name, x in diffs.items()}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--intervals",
        action="store_true",
        help="Also compute paired intervals with NumPy",
    )
    out = results()
    if parser.parse_args().intervals:
        out["95% intervals"] = intervals()
    print(json.dumps(out, indent=2))

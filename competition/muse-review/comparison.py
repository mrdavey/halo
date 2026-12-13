"""Regrade the archived Halo comparisons. No model inference or network calls."""

import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE / "evidence"


def read(name):
    return json.loads((EVIDENCE / name).read_bytes())


def validate(labels, scores):
    if (
        set(labels) != set(scores)
        or set(labels.values()) != {"A", "B"}
        or not all(math.isfinite(v) for v in scores.values())
    ):
        raise ValueError("Incomplete or invalid scores")


def area(labels, scores):
    validate(labels, scores)
    p, b = ([scores[k] for k, v in labels.items() if v == label] for label in "AB")
    return sum((x > y) + 0.5 * (x == y) for x in p for y in b) / (len(p) * len(b))


def compare(labels, pairs, arms, draws):
    def sampled(scores):
        p, b = np.array([[scores[k] for k in pair] for pair in pairs]).T
        diff = p[:, None] - b
        matrix = (diff > 0) + 0.5 * (diff == 0)
        return np.concatenate(
            [matrix[i[:, :, None], i[:, None, :]].mean(axis=(1, 2)) for i in np.array_split(draws, 25)]
        )

    base, trained = (area(labels, arms[s]) for s in ("base", "trained"))
    changes = sampled(arms["trained"]) - sampled(arms["base"])
    return {
        "base": base,
        "trained": trained,
        "delta": trained - base,
        "interval": np.quantile(changes, [0.025, 0.975]).tolist(),
    }


def queue(labels, scores, keep, tie_order):
    if len(tie_order) != len(labels) or set(tie_order) != set(labels):
        raise ValueError("Tie order must cover each host exactly once")
    priorities = {key: i for i, key in enumerate(tie_order)}
    for values in scores.values():
        validate(labels, values)
    order = sorted(labels, key=lambda k: (-scores["logistic"][k], priorities[k]))
    planets = {k for k in labels if labels[k] == "A"}
    reference = planets.intersection(order[: keep + 5])
    results = {}
    for name, values in scores.items():
        extension = sorted(order[keep:], key=lambda k: (-values[k], priorities[k]))[:5]
        recovered = planets.intersection(order[:keep] + extension)
        results[name] = {
            "count": len(recovered),
            "added": sorted(recovered - reference),
            "lost": sorted(reference - recovered),
        }
    return results


def release_charts(evidence, labels, pairs, draws):
    """Check three fresh processes per arm without treating repeated stars as new observations."""
    runs = evidence["runs"]
    expected = {(seed, arm) for seed in (43, 44, 45) for arm in ("base", "trained")}
    keyed = {(r["seed"], r["arm"]): r for r in runs}
    if expected != set(keyed) or len(runs) != 6 or len({r["started"] for r in runs}) != 6:
        raise ValueError("Missing or duplicate measurement")
    for r in runs:
        if area(labels, r["margins"]) != r["roc_auc"]:
            raise ValueError("Recorded AUC differs from the chart margins")
        if r["margins"] != keyed[43, r["arm"]]["margins"]:
            raise ValueError("The archived repeat runs no longer agree")
    arms = {arm: keyed[43, arm]["margins"] for arm in ("base", "trained")}
    return compare(labels, pairs, arms, draws)


def report():
    data = read("comparison.json")
    pairs = data["pairs"]
    labels = read("panel.json")["labels"]
    ids = {k: "AB"[j] for pair in pairs for j, k in enumerate(pair)}
    if len(pairs) != 32 or len(ids) != 64 or ids != labels:
        raise ValueError("Invalid matched pairs")
    draws = np.random.default_rng(1081).integers(0, len(pairs), (10000, len(pairs)))
    out = {}
    for mode in ("numbers", "charts", "fp32"):
        out[mode] = {}
        for name, run in data[mode].items():
            if run["base_revision"] != data["numbers"][name]["base_revision"]:
                raise ValueError("Mismatched model revisions")
            out[mode][name] = compare(labels, pairs, run["margins"], draws)
    out["release_charts"] = release_charts(read("chart-repeats.json"), labels, pairs, draws)
    budget = data["budget"]
    out["reviews"] = {str(n): queue(budget["labels"], budget["scores"], n - 5, budget["tie_order"]) for n in (20, 25)}
    return out


if __name__ == "__main__":
    print(json.dumps(report(), indent=2))  # noqa: T201

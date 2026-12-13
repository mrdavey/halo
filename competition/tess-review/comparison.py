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
    # Equal weights on midranks of the remaining stars, only for the 25-slot check.
    if keep == 20:
        remaining = order[keep:]
        arms = [scores[k] for k in ("qwen-chart", "trained-muse", "trained-inkling")]
        consensus = {
            k: sum((x[k] > x[j]) + 0.5 * (x[k] == x[j]) for x in arms for j in remaining)
            / (len(arms) * len(remaining))
            for k in remaining
        }
        scores = {**scores, "consensus": consensus}
    for name, values in scores.items():
        extension = sorted(order[keep:], key=lambda k: (-values[k], priorities[k]))[:5]
        recovered = planets.intersection(order[:keep] + extension)
        results[name] = {
            "count": len(recovered),
            "added": sorted(recovered - reference),
            "lost": sorted(reference - recovered),
        }
    return results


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
    budget = data["budget"]
    out["reviews"] = {str(n): queue(budget["labels"], budget["scores"], n - 5, budget["tie_order"]) for n in (20, 25)}
    return out


if __name__ == "__main__":
    print(json.dumps(report(), indent=2))  # noqa: T201

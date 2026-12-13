"""Regrade the primary and transfer comparisons from the original H100 answer logs."""

import argparse
import gzip
import json
from pathlib import Path
from statistics import mean

from stride_review_eval import MODEL, REVISION, SEEDS, digest, margins, roc_area

EVIDENCE = Path(__file__).resolve().parent / "evidence"
PANEL = "00268627b7881a663113c8662fa0fd577ed761b56dd58e5d4f19524c7584a635"
TRANSFER = "23b3da24d58b96cd6311fc019c3f6bf2e9d0e9a7354686f8543e4a0f3405e0e0"
CONFIG = "2633c809a92ac74fa1c2e2e6d1a01108395bb11b55c5a97ad89884479db9ccde"


def read(name):
    return json.loads((EVIDENCE / name).read_bytes())


def check_adapter(adapter):
    expected = {"adapter_model.safetensors": read("training.json")["weights"], "adapter_config.json": CONFIG}
    for name, signature in expected.items():
        if digest((adapter / name).read_bytes()) != signature:
            raise ValueError(f"Changed adapter file {name}")


def panel_metadata(path, signature):
    raw = path.read_bytes()
    panel = json.loads(raw)
    if digest(raw) != signature or digest((EVIDENCE.parent / "vllm_score.py").read_bytes()) != panel["engine"]:
        raise ValueError("Changed evaluation panel or inference engine")
    return panel


def paired_scores(panel, filename, signature, numerical):
    raw = (EVIDENCE / filename).read_bytes()
    if digest(raw) != signature:
        raise ValueError(f"Changed log {filename}")
    rows = [json.loads(line) for line in gzip.decompress(raw).splitlines()]
    if len(rows) != 2 * len(panel["records"]) or set(numerical) != set(panel["labels"]):
        raise ValueError("Incomplete paired results")
    scores = {"logistic": numerical}
    for method, arm in (("base", "base"), ("trained", "adapter")):
        scores[method] = margins(panel["records"], (r for r in rows if r["arm"] == arm), arm)
    return scores


def blend(scores, calibration):
    # Midranks relative to the original 34 monitoring stars, including half credit for ties.
    def rank(arm, key):
        x = scores[arm][key]
        return sum(2 * (row[arm] < x) + (row[arm] == x) for row in calibration)

    return {k: (rank("trained", k) + rank("logistic", k)) / (4 * len(calibration)) for k in scores["trained"]}


def accepted(labels, values, cutoff):
    return {k for k in values if labels[k] == "A" and values[k] >= cutoff}, {
        k for k in values if labels[k] == "B" and values[k] >= cutoff
    }


def review_budget(labels, scores, keep):
    order = sorted(labels, key=lambda k: (-scores["logistic"][k], k))
    first = order[:keep]
    planets = {k for k in labels if labels[k] == "A"}
    numerical = planets.intersection(order[: keep + 5])
    extra = sorted(order[keep:], key=lambda k: (-scores["trained"][k], k))[:5]
    trained = planets.intersection(first + extra)
    return {
        "reviews": keep + 5,
        "numerical": len(numerical),
        "with_qwen": len(trained),
        "gained": sorted(trained - numerical),
        "lost": sorted(numerical - trained),
    }


def verify_transfer(cutoffs, calibration):
    panel = panel_metadata(EVIDENCE / "transfer-panel.json", TRANSFER)
    runtime = read("transfer-runtime.json")
    if (
        runtime["lock"] != panel["reservation"]
        or runtime["weights"] != read("training.json")["weights"]
        or runtime["seed"] != 43
    ):
        raise ValueError("Changed transfer inputs")
    numerical = read("../transfer-sources.json")["numerical"]
    scores = paired_scores(panel, "transfer-43.jsonl.gz", runtime["answers"], numerical)
    scores["blend"] = blend(scores, calibration)
    expected = read("transfer.json")["all"]
    labels = panel["labels"]
    kept = {}
    for name, values in scores.items():
        kept[name], binaries = accepted(labels, values, cutoffs[name])
        if {"planet": len(kept[name]), "binary": len(binaries)} != expected["accepted"][name]:
            raise ValueError(f"Changed transfer result for {name}")
    print("Transfer, seed 43", expected["accepted"])  # noqa: T201
    for method, other in (("base", "trained"), ("trained", "base")):
        print(method, "only", sorted(kept[method] - kept[other]))  # noqa: T201
    for keep in (15, 20):
        print("Exploratory", review_budget(labels, scores, keep))  # noqa: T201


def check_interval(panel, predictions, expected):
    """Bootstrap complete matched pairs together across the three inference seeds."""
    import numpy as np  # noqa: PLC0415

    pairs = read("../sources.json")["groups"]["evaluation"]
    keys = sorted(key for pair in pairs for key in pair)
    views = {key: f"view-{i:04d}" for i, key in enumerate(keys)}
    if any(panel["labels"][views[key]] != "AB"[i] for pair in pairs for i, key in enumerate(pair)):
        raise ValueError("Bootstrap pairs do not match the evaluation labels")
    samples = np.random.default_rng(1081).integers(0, len(pairs), (10000, len(pairs)))

    def areas(scores):
        planet, binary = np.array([[scores[views[k]] for k in pair] for pair in pairs]).T

        def sampled(index):
            diff = planet[index][:, :, None] - binary[index][:, None, :]
            return ((diff > 0) + 0.5 * (diff == 0)).mean(axis=(1, 2))

        return np.concatenate([sampled(i) for i in np.array_split(samples, 25)])

    change = np.mean([areas(run["trained"]) - areas(run["base"]) for run in predictions], axis=0)
    interval = np.quantile(change, [0.025, 0.975]).tolist()
    if not np.allclose(interval, expected, rtol=0, atol=1e-12):
        raise ValueError("Changed paired interval")
    print("Paired 95% interval", interval)  # noqa: T201


def verify_recheck(receipt, cutoffs):
    """Grade the supplemental H200 results without changing the original H100 study."""
    runtime, *runs = receipt
    if runtime["adapter_sha256"] != read("training.json")["weights"] or runtime["device"] != "NVIDIA H200":
        raise ValueError("Unexpected verification checkpoint or device")
    expected = [("panel", s, PANEL) for s in SEEDS] + [("transfer", 43, TRANSFER)]
    for (kind, seed, signature), result in zip(expected, runs, strict=True):
        if (result["kind"], result["seed"], result["panel"], result["model"], result["revision"]) != (
            kind,
            seed,
            signature,
            MODEL,
            REVISION,
        ):
            raise ValueError("Unexpected verification panel, model or seed")
        panel = panel_metadata(EVIDENCE / ("panel.json" if kind == "panel" else "transfer-panel.json"), signature)
        if len(result["answers"]) != 2 * len(panel["records"]):
            raise ValueError("Missing verification predictions")
        for arm in ("base", "adapter"):
            answers = [r for r in result["answers"] if r["arm"] == arm]
            values = margins(panel["records"], answers, arm)
            threshold = cutoffs["trained" if arm == "adapter" else "base"]
            planets, binaries = accepted(panel["labels"], values, threshold)
            if roc_area(panel["labels"], values) != result["roc_area"][arm] or result["accepted"][arm] != {
                "planet": len(planets),
                "binary": len(binaries),
            }:
                raise ValueError("Recheck totals differ from the scored answers")
    return {arm: mean(run["roc_area"][arm] for run in runs[:-1]) for arm in ("base", "adapter")}, runs[-1]["accepted"]


def verify(adapter=None, interval=False):
    if adapter:
        check_adapter(adapter)
    panel = panel_metadata(EVIDENCE / "panel.json", PANEL)
    runtime = read("evaluation-runtime.json")
    if runtime["weights"] != read("training.json")["weights"] or runtime["lock"] != panel["reservation"]:
        raise ValueError("Changed adapter or panel reservation")
    results = read("results.json")
    calibration = read("calibration.json")
    cutoffs = results["cutoffs"]
    for name in ("base", "trained", "logistic"):
        if sorted((r[name] for r in calibration[::2]), reverse=True)[15] != cutoffs[name]:
            raise ValueError(f"Changed calibration cutoff for {name}")
    areas = []
    predictions = []
    for seed, run in zip(SEEDS, runtime["runs"], strict=True):
        if run["seed"] != seed:
            raise ValueError(f"Unexpected seed {seed}")
        scores = paired_scores(panel, f"seed-{seed}.jsonl.gz", run["sha256"], read("numerical.json"))
        scores["blend"] = blend(scores, calibration)
        predictions.append(scores)
        areas.append({name: roc_area(panel["labels"], values) for name, values in scores.items()})
        for name, values in scores.items():
            expected = results["seeds"][str(seed)][name]
            planets, binaries = accepted(panel["labels"], values, cutoffs[name])
            if (
                areas[-1][name] != expected["roc_area"]
                or len(planets) != expected["planets"]
                or len(binaries) != expected["binaries"]
            ):
                raise ValueError(f"Seed {seed} failed reproduction for {name}")
        print(seed, areas[-1])  # noqa: T201
    averages = {name: mean(row[name] for row in areas) for name in areas[0]}
    if any(results["mean"][name]["roc_area"] != value for name, value in averages.items()):
        raise ValueError("Changed headline means")
    print("Mean ROC AUC", averages)  # noqa: T201
    if interval:
        check_interval(panel, predictions, results["differences"]["trained_minus_base"]["roc_area"]["interval"])
    verify_transfer(cutoffs, calibration)
    print("Supplemental H200 mean and transfer", verify_recheck(read("recheck.json"), cutoffs))  # noqa: T201


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--interval", action="store_true", help="Recompute the confidence interval with NumPy")
    args = parser.parse_args()
    verify(args.adapter, args.interval)

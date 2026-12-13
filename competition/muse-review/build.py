"""Rebuild Muse numerical rows and matching chart panel from public TESS products."""

import argparse
import gzip
import io
import json
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import charts
import numpy as np
import requests
from astropy.io import fits
from photometry import measure

HERE = Path(__file__).resolve().parent
WORKER = threading.local()


def read_json(path):
    return json.loads(path.read_bytes())


def check_split(sources):
    ids = [k for pairs in sources["groups"].values() for pair in pairs for k in pair]
    stars = sources["stars"]
    if set(ids) != set(stars) or len({int(stars[k]["tic"]) for k in ids}) != len(ids):
        raise ValueError("A star is missing or repeated across the frozen splits")
    products = [v["sha256"] for row in stars.values() for v in row["products"]]
    if len(set(products)) != len(products) or len(products) != 2 * len(ids):
        raise ValueError("Missing or repeated observation")


def read_visit(data, product, row):
    with fits.open(io.BytesIO(data), memmap=False) as h:
        if int(h[0].header["TICID"]) != int(row["tic"]) or h[0].header["SECTOR"] != product["sector"]:
            raise ValueError("Unexpected star or sector")
        a = h[1].data
        t, p, s = (np.array(a[k], float) for k in ("TIME", "PDCSAP_FLUX", "SAP_FLUX"))
        good = (a["QUALITY"] == 0) & np.isfinite(t) & np.isfinite(p) & np.isfinite(s) & (p > 0) & (s > 0)
        return {**product, **measure(t[good], p[good], s[good], row)}


def from_archive(item):
    if not hasattr(WORKER, "http"):
        WORKER.http = requests.Session()
        WORKER.http.mount("https://", requests.adapters.HTTPAdapter(max_retries=2))
    key, row = item
    visits = []
    for product in row["products"]:
        filename = product["key"].split("/")[-1]
        urls = [
            "https://stpubdata.s3.amazonaws.com/" + product["key"],
            "https://s3.us-east-1.amazonaws.com/stpubdata/" + product["key"],
            "https://mast.stsci.edu/api/v0.1/Download/file?uri=mast:TESS/product/" + filename,
        ]
        # A truncated body can fail after the HTTP adapter has finished retrying.
        for attempt, url in enumerate(urls + urls):
            try:
                with WORKER.http.get(url, timeout=(15, 60)) as response:
                    response.raise_for_status()
                    data = response.content
                if charts.digest(data) != product["sha256"]:
                    raise ValueError("TESS product hash mismatch")
                break
            except (OSError, ValueError) as error:
                if attempt + 1 == 2 * len(urls):
                    raise RuntimeError(f"Unable to verify {filename}") from error
        visits.append(read_visit(data, product, row))
    return key, visits


def observations(sources, cache):
    if cache is None:
        with ThreadPoolExecutor(max_workers=4) as pool:
            return dict(pool.map(from_archive, sources["stars"].items()))
    values = {}
    for series, expected in sources["cache"].items():
        raw = (cache / (series + ".json.gz")).read_bytes()
        if charts.digest(raw) != expected:
            raise ValueError(f"Changed measurements for {series}")
        values.update(json.loads(gzip.decompress(raw))["data"])
    return values


def extract(sources, cache):
    visits = observations(sources, cache)
    return {k: charts.features(visits[k], row["width"] / row["period"]) for k, row in sources["stars"].items()}


NAMES = (
    "event_strength_z",
    "depth_ppm",
    "odd_even_z",
    "secondary_repeat_z",
    "abs_secondary_offset_from_half_cycles",
    "midpoint_z",
    "secondary_to_primary_snr_ratio",
    "weakest_visit_z",
    "wing_depth_ratio",
    "core_minus_wing_ratio",
    "visit_depth_difference_z",
    "sap_depth_difference_ratio",
    "odd_even_shape_difference_ratio",
    "depth_mad_ratio",
)
QUESTION = "Classify the supplied TESS orbit. A = planet, B = eclipsing binary. Answer one letter."
EXPLANATION = (
    " z denotes significance, cycles are orbital phase, ppm is parts per million. "
    "Ratios are dimensionless. null means unavailable. Fair summary zeros retain the original convention."
)


def text(info):
    fields = {name: info[0][field] for name, field in zip(NAMES, charts.FIELDS, strict=True)}
    return QUESTION + EXPLANATION + "\n" + json.dumps(fields, separators=(",", ":"), allow_nan=False)


def lines(rows):
    return "".join(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n" for row in rows).encode()


def build(dest, cache=None):
    if dest.exists():
        raise FileExistsError(dest)
    sources = read_json(HERE / "sources.json")
    check_split(sources)
    order = sources["order"]
    labels = {k: "AB"[j] for pair in sources["groups"]["train"] for j, k in enumerate(pair)}
    if len(order) != 85 or set(order) != set(labels) or len(labels) != 68:
        raise ValueError("Training roster or repetitions changed")
    info = extract(sources, cache)
    train = lines(
        {"messages": [{"role": "user", "content": text(info[k])}, {"role": "assistant", "content": labels[k]}]}
        for k in order
    )
    key = {k: "AB"[j] for pair in sources["groups"]["evaluation"] for j, k in enumerate(pair)}
    views = {f"view-{i:04d}": k for i, k in enumerate(sorted(key))}
    numbers = lines({"case": view, "prompt": text(info[k])} for view, k in views.items())
    evidence = read_json(HERE / "evidence/comparison.json")["original_files"]
    if charts.digest(train) != evidence["training"] or charts.digest(numbers) != evidence["numbers"]:
        raise ValueError("Numerical examples differ from the original inputs")
    manifest = HERE / "evidence/panel.json"
    panel = read_json(manifest)
    if (
        charts.digest(charts.PROMPT.encode()) != panel["prompt"]
        or {v: key[k] for v, k in views.items()} != panel["labels"]
    ):
        raise ValueError("Changed prompt or evaluation labels")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        data = Path(tmp) / "data"
        out = data / "panel"
        out.mkdir(parents=True)
        (data / "train.jsonl").write_bytes(train)
        (data / "numbers.jsonl").write_bytes(numbers)
        (out / "prompt.txt").write_text(charts.PROMPT)
        (out / "manifest.json").write_bytes(manifest.read_bytes())
        for view, k in views.items():
            image = charts.chart(info[k])
            if charts.digest(image) != panel["records"][view]["sha256"]:
                raise ValueError(f"Changed image {view}")
            (out / (view + ".png")).write_bytes(image)
        data.rename(dest)
    print("Matched 85 training rows, 64 numerical controls and 64 original charts")  # noqa: T201


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("muse-data"))
    parser.add_argument(
        "--measurements", type=Path, help="Directory with verified fair and stride measurement archives"
    )
    args = parser.parse_args()
    build(args.output, args.measurements)

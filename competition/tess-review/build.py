"""Rebuild Halo training shards and the sealed evaluation panel from public TESS products."""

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
from shards import write_dataset

HERE = Path(__file__).resolve().parent
WORKER = threading.local()


def read_json(path):
    return json.loads(path.read_bytes())


def check_split(sources, transfer=None):
    ids = [k for pairs in sources["groups"].values() for pair in pairs for k in pair]
    stars = sources["stars"]
    if transfer is not None:
        ids.extend(transfer["stars"])
        stars = {**stars, **transfer["stars"]}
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
        for url in urls:
            try:
                with WORKER.http.get(url, timeout=(15, 60)) as response:
                    response.raise_for_status()
                    data = response.content
                if charts.digest(data) != product["sha256"]:
                    raise ValueError("TESS product hash mismatch")
                break
            except (OSError, ValueError) as error:
                if url == urls[-1]:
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


def write_panel(panel, filename, features, labels, fit, numerical, seen):
    panel.mkdir()
    manifest = (HERE / "evidence" / filename).read_bytes()
    meta = json.loads(manifest)
    if charts.digest(charts.PROMPT.encode()) != meta["prompt"]:
        raise ValueError("Changed evaluation prompt")
    (panel / "prompt.txt").write_text(charts.PROMPT)
    if len(labels) != len(meta["records"]):
        raise ValueError("Incomplete panel")
    for i, key in enumerate(sorted(labels)):
        name = f"view-{i:04d}"
        image = charts.chart(features[key])
        h = charts.digest(image)
        if h in seen or h != meta["records"][name]["sha256"] or labels[key] != meta["labels"][name]:
            raise ValueError(f"Repeated or changed image or label for {name}")
        seen.add(h)
        score = charts.weighted(features[key][0], fit)
        if not np.isclose(score, numerical[name], atol=1e-6, rtol=0):
            raise ValueError(f"Numerical comparison changed for {name}")
        (panel / (name + ".png")).write_bytes(image)
    (panel / "manifest.json").write_bytes(manifest)


def build(dest, cache=None):
    if dest.exists():
        raise FileExistsError(dest)
    sources = read_json(HERE / "sources.json")
    transfer = read_json(HERE / "transfer-sources.json")
    check_split(sources, transfer)
    features = extract(sources, cache)
    groups = sources["groups"]
    fit = charts.fit(groups["train"], features)
    hashes, records = charts.training_charts(groups, features)
    seen = {h for views in hashes.values() for h in views}
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        out = Path(temp) / "release-data"
        out.mkdir()
        counts = write_dataset(records, out / "training", sources["arrow"])
        labels = {key: "AB"[i] for pair in groups["evaluation"] for i, key in enumerate(pair)}
        numerical = read_json(HERE / "evidence/numerical.json")
        write_panel(out / "panel", "panel.json", features, labels, fit, numerical, seen)
        extra = extract(transfer, cache)
        labels = {key: row["label"] for key, row in transfer["stars"].items()}
        write_panel(out / "transfer", "transfer-panel.json", extra, labels, fit, transfer["numerical"], seen)
        out.rename(dest)
    print(f"Verified Arrow rows {counts}, 64 primary and {len(extra)} transfer charts")  # noqa: T201


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("release-data"))
    parser.add_argument(
        "--measurements",
        type=Path,
        help="Optional directory with original fair.json.gz, stride.json.gz and transfer.json.gz",
    )
    args = parser.parse_args()
    build(args.output, args.measurements)

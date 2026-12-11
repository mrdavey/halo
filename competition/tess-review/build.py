"""Rebuild Halo training shards and the sealed evaluation panel from public TESS products."""

import argparse
import gzip
import io
import json
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import charts
import numpy as np
import requests
from astropy.io import fits
from photometry import measure
from shards import write_dataset

HERE = Path(__file__).resolve().parent


def read_json(path):
    return json.loads(path.read_bytes())


def check_split(sources):
    ids = [k for pairs in sources["groups"].values() for pair in pairs for k in pair]
    if set(ids) != set(sources["stars"]) or len({sources["stars"][k]["tic"] for k in ids}) != len(ids):
        raise ValueError("A star is missing or repeated across the frozen splits")


def read_visit(data, product, row):
    with fits.open(io.BytesIO(data), memmap=False) as h:
        if int(h[0].header["TICID"]) != int(row["tic"]) or h[0].header["SECTOR"] != product["sector"]:
            raise ValueError("Unexpected star or sector")
        a = h[1].data
        t, p, s = (np.array(a[k], float) for k in ("TIME", "PDCSAP_FLUX", "SAP_FLUX"))
        good = (a["QUALITY"] == 0) & np.isfinite(t) & np.isfinite(p) & np.isfinite(s) & (p > 0) & (s > 0)
        return {**product, **measure(t[good], p[good], s[good], row)}


def from_archive(item):
    key, row = item
    visits = []
    for product in row["products"]:
        filename = product["key"].split("/")[-1]
        urls = [
            "https://stpubdata.s3.amazonaws.com/" + product["key"],
            "https://mast.stsci.edu/api/v0.1/Download/file?uri=mast:TESS/product/" + filename,
        ]
        for url in urls:
            try:
                with requests.get(url, timeout=(10, 60)) as response:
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


def build(dest, cache=None):
    if dest.exists():
        raise FileExistsError(dest)
    sources = read_json(HERE / "sources.json")
    check_split(sources)
    visits = observations(sources, cache)
    features = {k: charts.features(visits[k], row["width"] / row["period"]) for k, row in sources["stars"].items()}
    _, records = charts.training_charts(sources["groups"], features)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        out = Path(temp) / "release-data"
        out.mkdir()
        counts = write_dataset(records, out / "training", sources["arrow"])
        panel = out / "panel"
        panel.mkdir()
        manifest = (HERE / "evidence/panel.json").read_bytes()
        meta = json.loads(manifest)
        if charts.digest(charts.PROMPT.encode()) != meta["prompt"]:
            raise ValueError("Changed evaluation prompt")
        (panel / "prompt.txt").write_text(charts.PROMPT)
        labels = {key: "AB"[i] for pair in sources["groups"]["evaluation"] for i, key in enumerate(pair)}
        if len(labels) != len(meta["records"]):
            raise ValueError("Incomplete panel")
        for i, key in enumerate(sorted(labels)):
            name = f"view-{i:04d}"
            image = charts.chart(features[key])
            if charts.digest(image) != meta["records"][name]["sha256"] or labels[key] != meta["labels"][name]:
                raise ValueError(f"Changed evaluation image or label for {name}")
            (panel / (name + ".png")).write_bytes(image)
        (panel / "manifest.json").write_bytes(manifest)
        out.rename(dest)
    print(f"Verified Arrow rows {counts} and {len(labels)} evaluation charts")  # noqa: T201


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("release-data"))
    parser.add_argument(
        "--measurements", type=Path, help="Optional directory with original fair.json.gz and stride.json.gz"
    )
    args = parser.parse_args()
    build(args.output, args.measurements)

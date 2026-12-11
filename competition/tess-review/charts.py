"""Registered two-visit chart and comparison model."""

import hashlib
import io

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import uniform_filter1d
from scipy.optimize import minimize
from scipy.special import expit

PHASE = 512
PROMPT = (
    "Classify this TESS transit. A = planet, B = eclipsing binary. Answer one letter. "
    "Blue and green are two visits. Top left shows the main transit, top right compares alternating events. "
    "The middle shows a scan for additional eclipses across the orbit with the main dip removed. "
    "Dips point down. A repeated secondary away from midpoint, alternating depths or V-shaped dips can suggest a binary. "
    "Consider relative shape, odd-even and visit agreement, and eclipse strength together."
)
FIELDS = (
    "strength",
    "depth",
    "parity",
    "repeat",
    "phase",
    "half",
    "fraction",
    "weak",
    "wings",
    "shape",
    "variability",
    "aperture",
    "alternation",
    "scatter",
)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def safe_ratio(x, y):
    return np.divide(x, y, out=np.zeros_like(x, dtype=float), where=y > 0)


def secondary(views, width):
    """Scan repeatable dips anywhere outside 1.75 transit widths in phase."""
    centers = (np.arange(PHASE) + 0.5) / PHASE
    outside = np.minimum(centers, 1 - centers) > 1.75 * width
    tracks = []
    for v in views:
        n, sums = np.asarray(v["phase"], float)

        def box(frac, data=(n, sums)):
            size = 1 + 2 * round(width * frac * PHASE / 2)
            return [uniform_filter1d(x, size, mode="wrap") * size for x in data]

        a, b = box(0.7)
        c, d = box(2.2)
        nref = c - a
        err = np.sqrt(1 / np.maximum(1, a) + 1 / np.maximum(1, nref))
        z = (safe_ratio(b, a) - safe_ratio(d - b, nref)) / err
        z = np.where((a >= 5) & (nref >= 8) & outside, z, 0)
        # The phase baseline allows for excess variability outside the primary.
        z = z / max(1.0, 1.4826 * float(np.median(abs(z[outside]))))
        tracks.append(z)
    common = np.minimum(*tracks)
    best = int(np.argmax(np.where(outside, common, -np.inf)))
    return (
        np.array(tracks),
        float(centers[best]),
        float(common[best]),
        float(max(common[PHASE // 2 - 1 : PHASE // 2 + 1])),
    )


def features(visits, phase_width):
    if len(visits) != 2 or visits[0]["sector"] == visits[1]["sector"] or any(not v["events"] for v in visits):
        raise ValueError("Need distinct covered visits")
    events = [e for v in visits for e in v["events"]]
    pdc = np.array([e[1] for e in events])
    sap = np.array([e[2] for e in events])
    strength = float(np.median(pdc[:, 2]))
    depth = max(1.0, float(np.median(pdc[:, 0])))
    if strength < 1 or not np.isfinite(pdc).all():
        raise ValueError("Not an enrolled event series")
    odd = np.array([e[0] % 2 for e in events], bool)

    def compare(mask):
        if np.all(mask) or not np.any(mask):
            return 0.0
        first, second = (pdc[m] for m in (mask, ~mask))
        gap = abs(np.median(first[:, 0]) - np.median(second[:, 0]))
        return float(gap / np.sqrt(sum(np.median(a[:, 1]) ** 2 / len(a) for a in (first, second))))

    parity = compare(odd)
    variability = compare(np.arange(len(events)) < len(visits[0]["events"]))
    scatter = 1.4826 * np.median(abs(pdc[:, 0] - np.median(pdc[:, 0]))) / depth
    aperture = abs(1 - np.median(sap[:, 0]) / depth)
    weak = min(np.median([e[1][2] for e in v["events"]]) for v in visits)
    shapes = np.array([r["shape"] for r in visits], float)

    def folded(rows):
        return safe_ratio(rows[:, 1], rows[:, 0])

    primary = folded(shapes.sum(axis=1))
    alternate = folded(shapes.sum(axis=0))
    x = (np.arange(40) + 0.5) / 16 - 1.25
    norm = max(0.05, float(np.mean(primary[:, abs(x) < 0.25])))
    primary = primary / norm
    alternate = alternate / norm
    wings = np.mean(primary[:, (abs(x) > 0.27) & (abs(x) < 0.44)])
    shape = np.mean(primary[:, abs(x) < 0.13]) - wings
    alternation = np.mean(abs(np.diff(alternate[:, abs(x) < 0.45], axis=0)))
    tracks, phase, repeat, half = secondary(visits, phase_width)
    fraction = max(repeat, 0) / max(1, strength * np.sqrt(len(events) / 2))
    f = dict(
        zip(
            FIELDS,
            map(
                float,
                (
                    strength,
                    depth,
                    parity,
                    repeat,
                    abs(0.5 - phase),
                    half,
                    fraction,
                    weak,
                    wings,
                    shape,
                    variability,
                    aperture,
                    alternation,
                    scatter,
                ),
            ),
            strict=True,
        )
    )
    if not np.isfinite(list(f.values())).all():
        raise ValueError("Invalid evidence features")
    return f, primary, alternate, tracks


def vector(features):
    return np.arcsinh([features[k] for k in FIELDS])


def numerical(features):
    return (
        -max(0.0, features["parity"] - 2)
        - max(0.0, features["repeat"] - 2)
        - 0.5 * max(0.0, features["variability"] - 3)
        - 2 * max(0.0, features["shape"] - 0.35)
    )


def fit(train, features):
    ids = [k for pair in train for k in pair]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Repeated learning target")
    x = np.array([vector(features[k][0]) for k in ids])
    y = np.tile([1.0, 0.0], len(train))
    mean, scale = x.mean(0), np.maximum(x.std(0), 1e-6)
    z = np.column_stack([np.ones(len(x)), np.clip((x - mean) / scale, -4, 4)])

    def loss(beta):
        proj = z @ beta
        cost = np.sum(np.logaddexp(0, proj) - y * proj) + 2 * (beta[1:] @ beta[1:])
        grad = z.T @ (expit(proj) - y) + 4 * np.r_[0.0, beta[1:]]
        return cost, grad

    result = minimize(loss, np.zeros(z.shape[1]), method="L-BFGS-B", jac=True)
    if not result.success:
        raise ValueError("Numerical fit did not converge")
    return {"mean": mean.round(10).tolist(), "scale": scale.round(10).tolist(), "beta": result.x.round(9).tolist()}


def weighted(features, model):
    values = (vector(features) - model["mean"]) / model["scale"]
    return float(np.r_[1.0, np.clip(values, -4, 4)] @ model["beta"])


def chart(info, swap=False, mirror=False):
    f, primary, alternate, tracks = info
    canvas = Image.new("RGB", (480, 352), "white")
    d = ImageDraw.Draw(canvas)

    def draw(x, width, y, scale, values, label, exchange):
        d.text((x, y - 32), label, fill="#253951")
        d.line((x, y, x + width, y), fill="#a0acb9")
        for row, color in zip(values[::-1] if swap and exchange else values, ("#0059ac", "#03985d"), strict=True):
            z = row[::-1] if mirror else row
            xy = [
                (x + round(width * i / (len(z) - 1)), y + round(np.clip(n * scale, -17, 53))) for i, n in enumerate(z)
            ]
            d.line(xy, fill=color, width=2)

    draw(10, 213, 36, 31, primary, "Primary by visit", True)
    draw(254, 212, 36, 31, alternate, "Odd and even", False)
    draw(10, 456, 129, 3.4, tracks, "Secondary eclipse search across phase", True)
    for i, key in enumerate(
        (
            "strength",
            "depth",
            "parity",
            "repeat",
            "half",
            "fraction",
            "weak",
            "wings",
            "shape",
            "variability",
            "aperture",
            "scatter",
        )
    ):
        x = 8 + 239 * (i // 6)
        y = 194 + 25 * (i % 6)
        label = {
            "depth": "Depth ppm",
            "repeat": "Repeat z",
            "half": "Midpoint z",
            "fraction": "Relative z",
            "weak": "Worst visit",
            "parity": "Odd-even z",
        }.get(key, key.title())
        d.text((x, y), label, fill="#21354a")
        val = f[key]
        end = (
            x
            + 85
            + round(
                69
                * np.clip(
                    np.arcsinh(val)
                    / (
                        11
                        if key == "depth"
                        else 4
                        if key in ("strength", "weak", "repeat", "half", "parity", "variability")
                        else 1
                    ),
                    -0.15,
                    1,
                )
            )
        )
        d.rectangle((min(end, x + 85), y + 3, max(end, x + 85), y + 10), fill="#bc6237")
        d.text((x + 161, y), f"{val:.3g}", fill="#183142")
    stream = io.BytesIO()
    canvas.save(stream, format="PNG")
    return stream.getvalue()


def training_charts(groups, info):
    hashes = {}
    records = {"train": [], "test": []}
    for split, out in (("train", "train"), ("cal", "test")):
        keys = {k: i for p in groups[split] for i, k in enumerate(p)}
        for key in sorted(keys):
            hashes[key] = []
            for view in range(4 if out == "train" else 1):
                image = chart(info[key], bool(view & 1), bool(view & 2))
                hashes[key].append(digest(image))
                records[out].append(
                    {
                        "images": [{"bytes": image, "path": None}],
                        "texts": [{"user": PROMPT, "assistant": "AB"[keys[key]]}],
                    }
                )
    return hashes, records

"""Measure registered transit windows in a public TESS light curve."""

import math

import numpy as np
from scipy.ndimage import median_filter

PHASE = 512


def detrend(t, y, width):
    """Estimate slow variations on a 20-minute time grid, then retain two-minute samples."""
    base = np.median(y)
    y = y / base - 1
    index = np.floor((t - t[0]) * 72).astype(int)
    n = index[-1] + 1
    boxes = np.bincount(index, minlength=n)
    ok = boxes > 0
    binned = np.bincount(index, weights=y, minlength=n)[ok] / boxes[ok]
    x = np.arange(n)
    smooth = median_filter(np.interp(x, x[ok], binned), size=1 + 2 * round(36 * max(0.65, 6 * width)), mode="nearest")
    z = np.interp((t - t[0]) * 72, x + 0.5, smooth) - y
    sigma = float(1.4826 * np.median(np.abs(np.diff(z))) / math.sqrt(2))
    if sigma <= 0 or not np.isfinite(sigma):
        raise ValueError("No finite cadence noise")
    return z, sigma


def local_bins(offset, y, keep):
    ix = np.floor(16 * (offset[keep] + 1.25)).astype(int)
    count = np.bincount(ix, minlength=40)
    sums = np.bincount(ix, weights=y[keep], minlength=40)
    return [list(map(int, count)), np.round(sums, 5).tolist()]


def measure(t, pdc, sap, clock):
    p, e, w = (clock[k] for k in ("period", "epoch", "width"))
    if len(t) < 2000 or not np.all(np.diff(t) > 0):
        raise ValueError("Insufficient ordered good cadences")
    cycle = np.rint((t - e) / p).astype(int)
    off = (t - e - p * cycle) / w
    series = [detrend(t, y, w) for y in (pdc, sap)]
    rows = []
    for c in np.unique(cycle):
        x = np.flatnonzero(cycle == c)
        lead = x[(off[x] >= -1.5) & (off[x] < -0.8)]
        trail = x[(off[x] > 0.8) & (off[x] <= 1.5)]
        center = x[abs(off[x]) <= 0.35]
        if min(len(center), len(lead), len(trail)) < max(4, math.ceil(0.25 * w * 720)):
            continue
        baseline = np.r_[lead, trail]
        values = []
        for d, sigma in series:
            delta = float(np.mean(d[center]) - np.mean(d[baseline]))
            err = sigma * math.sqrt(1 / len(center) + 1 / len(baseline))
            values.append([round(delta * 1e6, 5), round(err * 1e6, 5), round(delta / err, 6)])
        rows.append([int(c), *values])
    z, sigma = series[0]
    # Clipping here affects only the diagnostic folds, never the matched event strengths.
    scale = max(10 * sigma, 4 * abs(np.median(z[abs(off) < 0.35]))) if np.any(abs(off) < 0.35) else 10 * sigma
    z = np.clip(z, -scale, scale) / sigma
    ix = (np.floor(((t - e) / p % 1) * PHASE).astype(int)) % PHASE
    phase = [
        np.bincount(ix, minlength=PHASE).tolist(),
        np.round(np.bincount(ix, weights=z, minlength=PHASE), 5).tolist(),
    ]
    core = (off >= -1.25) & (off < 1.25)
    return {
        "events": rows,
        "phase": phase,
        "shape": [local_bins(off, z, core & (cycle % 2 == k)) for k in (0, 1)],
        "cadences": len(t),
    }

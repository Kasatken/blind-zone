"""FITS -> fixed 30-minute grid, detrending and noise normalisation.

Everything after `load_fits` is mirrored in web/src/science.ts and checked for parity.
"""
import warnings
from concurrent.futures import ProcessPoolExecutor

import csv
import numpy as np
from astropy.io import fits
from numba import njit

from .config import CATALOGS, DATA, N_CADENCES
from .fetch import path_for

WINDOW = 24            # half-width of the detrending window, cadences (about one day in total)
PROCESSED = DATA / "processed" / "curves.npz"


def load_fits(path):
    """Return (flux on grid relative to its median, NaN = missing; time of cadence 0; header info)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with fits.open(path, memmap=False) as h:
            head, d = h[0].header, h[1].data
            t = np.asarray(d["TIME"], float)
            f = np.asarray(d["PDCSAP_FLUX"], float)
            c = np.asarray(d["CADENCENO"], int)
            q = np.asarray(d["QUALITY"], int)
            crowd = h[1].header.get("CROWDSAP")
    good = np.isfinite(t) & np.isfinite(f) & (q == 0)
    if good.sum() < 500:
        return None
    idx = c - c[0]
    good &= idx < N_CADENCES
    grid = np.full(N_CADENCES, np.nan, np.float32)
    med = np.median(f[good])
    if not med > 0:
        return None
    grid[idx[good]] = f[good] / med
    t0 = float(np.median(t[good] - idx[good] * (1800.0 / 86400.0)))
    info = {k: head.get(v) for k, v in dict(tmag="TESSMAG", teff="TEFF", logg="LOGG", rad="RADIUS").items()}
    info = {k: float(v) if isinstance(v, (int, float)) else np.nan for k, v in info.items()}
    info["crowd"] = float(crowd) if isinstance(crowd, (int, float)) else np.nan
    return grid, t0, info


@njit(cache=True)
def nanmedian(x):
    v = np.sort(x[~np.isnan(x)])
    m = len(v)
    if m == 0:
        return np.nan
    return v[m // 2] if m % 2 else 0.5 * (v[m // 2 - 1] + v[m // 2])


@njit(cache=True)
def local_trend(x, half):
    """Robust local straight line (Tukey biweight) through the points in [i-half, i+half].

    A plain running median is biased next to gaps, where the window is one-sided, and that
    bias looks exactly like a transit. A local slope removes it; outliers (dips) get zero weight.
    """
    n = len(x)
    out = np.full(n, np.nan)
    y = np.empty(2 * half + 1); u = np.empty(2 * half + 1); r = np.empty(2 * half + 1)
    for i in range(n):
        if np.isnan(x[i]):
            continue
        m = 0
        for j in range(max(0, i - half), min(n, i + half + 1)):
            if not np.isnan(x[j]):
                y[m] = x[j]; u[m] = (j - i) / half; m += 1
        a, b = nanmedian(y[:m]), 0.0
        for _ in range(6):
            for k in range(m):
                r[k] = y[k] - a - b * u[k]
            c = 5.0 * 1.4826 * nanmedian(np.abs(r[:m]))
            if c <= 0:
                break
            w0 = w1 = w2 = v0 = v1 = 0.0
            for k in range(m):
                q = r[k] / c
                if abs(q) < 1:
                    w = (1 - q * q) ** 2
                    w0 += w; w1 += w * u[k]; w2 += w * u[k] * u[k]
                    v0 += w * y[k]; v1 += w * y[k] * u[k]
            det = w0 * w2 - w1 * w1
            if det < 1e-6 * w0 * w0:
                if w0 > 0:
                    a, b = v0 / w0, 0.0
                break
            a, b = (v0 * w2 - v1 * w1) / det, (v1 * w0 - v0 * w1) / det
        out[i] = a
    return out


@njit(cache=True)
def detrend(flux):
    """Return (residual in units of sigma, trend, sigma)."""
    f = flux.astype(np.float64)
    trend = local_trend(f, WINDOW)
    r = f / trend - 1.0
    sigma = 1.4826 * nanmedian(np.abs(r - nanmedian(r)))
    return r / sigma, trend, sigma


def _load(job):
    tic, sector, role = job
    p = path_for(tic, sector)
    out = load_fits(p) if p.exists() else None
    return None if out is None else (tic, sector, role, *out)


def build():
    with open(CATALOGS / "selection.csv") as f:
        jobs = [(int(r["tic"]), int(r["sector"]), r["role"]) for r in csv.DictReader(f)]
    with ProcessPoolExecutor(6) as ex:
        rows = [r for r in ex.map(_load, jobs, chunksize=32) if r is not None]
    keys = ("tmag", "teff", "logg", "rad", "crowd")
    PROCESSED.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        PROCESSED,
        tic=np.array([r[0] for r in rows]), sector=np.array([r[1] for r in rows]),
        role=np.array([r[2] for r in rows]), flux=np.stack([r[3] for r in rows]),
        t0=np.array([r[4] for r in rows]),
        **{k: np.array([r[5][k] for r in rows], np.float32) for k in keys})
    print("curves:", len(rows), "of", len(jobs))


if __name__ == "__main__":
    build()

"""Two classical detectors, both built on box-shaped matched filters.

single : the deepest single dip (Kepler/TESS pipelines call this the SES)
bls    : box least squares style search, the same dips folded at a trial period (MES),
         at least two transits with data are required
Noise is measured per star and per duration, so red noise does not flatter either method.
"""
import numpy as np
from numba import njit, prange

DURATIONS = np.array([3, 5, 8, 13])     # cadences: 1.5, 2.5, 4 and 6.5 hours
P_MIN, P_MAX = 24.0, 1200.0             # trial periods in cadences: 0.5 to 25 days
DLNP = 1.0 / 1312                       # neighbouring periods drift apart by one cadence per sector


def period_grid():
    return np.exp(np.arange(np.log(P_MIN), np.log(P_MAX), DLNP))


@njit(cache=True)
def single_events(x):
    """SES for each duration and centre; NaN where fewer than 60% of box cadences have data."""
    n = len(x)
    out = np.full((len(DURATIONS), n), np.nan)
    cs = np.zeros(n + 1); cn = np.zeros(n + 1)
    for i in range(n):
        ok = not np.isnan(x[i])
        cs[i + 1] = cs[i] + (min(x[i], 5.0) if ok else 0.0)   # flares must not hide dips
        cn[i + 1] = cn[i] + (1 if ok else 0)
    for di in range(len(DURATIONS)):
        d = DURATIONS[di]; h = d // 2
        row = np.full(n, np.nan)
        for i in range(h, n - (d - h) + 1):
            a, b = i - h, i - h + d
            m = cn[b] - cn[a]
            if m >= 0.6 * d:
                row[i] = -(cs[b] - cs[a]) / m
        v = np.sort(row[~np.isnan(row)])
        if len(v) < 100:
            continue
        med = v[len(v) // 2]
        mad = np.sort(np.abs(v - med))[len(v) // 2] * 1.4826
        out[di] = (row - med) / mad
    return out


@njit(cache=True)
def best_single(ses):
    """(score, centre cadence, duration)"""
    best, bi, bd = -1e9, 0, 0
    for di in range(ses.shape[0]):
        for i in range(ses.shape[1]):
            v = ses[di, i]
            if v > best:
                best, bi, bd = v, i, DURATIONS[di]
    return best, bi, bd


@njit(cache=True, fastmath=True)
def fold_sums(val, ok, p, S, M):
    """Sum and count of a series folded at period p, for every integer epoch < p (vectorised)."""
    n, m = len(val), int(np.ceil(p))
    S[:m] = 0; M[:m] = 0
    k = 0
    while True:
        off = int(k * p + 0.5)
        if off >= n:
            return m
        c = min(m, n - off)
        a, b, s, q = val[off:off + c], ok[off:off + c], S[:c], M[:c]
        for e in range(c):
            s[e] += a[e]
        for e in range(c):
            q[e] += b[e]
        k += 1


@njit(cache=True)
def fold_one(row, p, e):
    """Exact (sum, count, maximum) of the points at epoch e and period p."""
    s, m, top, k = 0.0, 0, -1e9, 0
    while True:
        i = int(k * p + 0.5) + e
        if i >= len(row):
            return s, m, top
        if not np.isnan(row[i]):
            s += row[i]; m += 1; top = max(top, row[i])
        k += 1


@njit(cache=True)
def split_nan(row):
    val, ok = np.zeros(len(row), np.float32), np.zeros(len(row), np.float32)
    for i in range(len(row)):
        if not np.isnan(row[i]):
            val[i] = row[i]; ok[i] = 1
    return val, ok


@njit(cache=True)
def best_folded(ses, periods):
    """(score, epoch cadence, period, duration, number of transits)"""
    n = ses.shape[1]
    best, bt, bp, bd, bn = 0.0, 0.0, 0.0, 0, 0
    S, M = np.empty(n + 1, np.float32), np.empty(n + 1, np.float32)
    for di in range(ses.shape[0]):
        val, ok = split_nan(ses[di])
        for p in periods:
            for e in range(fold_sums(val, ok, p, S, M)):
                if M[e] < 2 or S[e] <= 0 or S[e] * S[e] <= best * best * M[e]:
                    continue
                s, m, top = fold_one(ses[di], p, e)
                # one glitch folded with noise is not a planet: the other dips must carry weight
                if s / np.sqrt(m) <= best or (s - top) / (m - 1) < 0.5 * s / m:
                    continue
                best, bt, bp, bd, bn = s / np.sqrt(m), float(e), p, DURATIONS[di], m
    return best, bt, bp, bd, bn


@njit(parallel=True, cache=True)
def run_batch(xs, periods):
    """rows: single score, centre, dur, bls score, epoch, period, dur, n"""
    out = np.zeros((len(xs), 8))
    for i in prange(len(xs)):
        ses = single_events(xs[i])
        a = best_single(ses)
        b = best_folded(ses, periods)
        out[i, 0], out[i, 1], out[i, 2] = a
        out[i, 3], out[i, 4], out[i, 5], out[i, 6], out[i, 7] = b
    return out

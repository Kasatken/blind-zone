"""Look for transit-like signals around quiet stars: the network's strongest out-of-fold alarms.

By construction about 1% of stars land above a 1% false-alarm threshold, so a signal here is a
question, not a planet. Cheap checks sort out the common impostors.
"""
import json, sys

import numpy as np
from numba import njit

from .config import ARTIFACTS, CADENCE
from .detect import METHODS
from .evaluate import blank, false_alarm_rate
from .synth import FOLDS, Stars


def measure(x, sigma, centre):
    """Depth (fraction), width (hours) and one-sided gap flag of the dip nearest a cadence."""
    x = x.copy(); lost = np.isnan(x)
    for j in np.flatnonzero(lost[1:-1] & ~lost[:-2] & ~lost[2:]) + 1:           # one lost point must not cut a dip in two
        x[j] = (x[j - 1] + x[j + 1]) / 2
    a, b = max(0, centre - 4), min(len(x), centre + 5)
    if np.isnan(x[a:b]).all():
        return centre, 0.0, 0.0, True, False
    i = a + int(np.nanargmin(np.where(np.isnan(x[a:b]), np.inf, x[a:b])))
    depth = -np.nanmedian(np.sort(x[max(0, i - 1):i + 2])[:2])
    lo = hi = i
    while lo > 0 and x[lo - 1] < -depth / 2:
        lo -= 1
    while hi < len(x) - 1 and x[hi + 1] < -depth / 2:
        hi += 1
    left, right = x[max(0, lo - 6):lo], x[hi + 1:hi + 7]
    edge = bool(np.isfinite(left).sum() < 4 or np.isfinite(right).sum() < 4)
    # a real transit sits on a flat curve; steps, ramps and flashes next to the dip mean trouble
    near = np.r_[x[max(0, lo - 30):max(0, lo - 1)], x[hi + 2:hi + 31]]
    near = near[np.isfinite(near)]
    smooth = np.convolve(near, np.ones(3) / 3, "valid")
    disturbed = bool(len(smooth) and np.abs(smooth).max() > 0.5 * depth)
    return i, depth * sigma, (hi - lo + 1) * CADENCE * 24, edge, disturbed


@njit(cache=True)
def _phase_profile(y, period, nb):
    s, c = np.zeros(nb), np.zeros(nb)
    for i in range(len(y)):
        if not np.isnan(y[i]):
            b = int((i * CADENCE / period) % 1 * nb) % nb
            s[b] += y[i]; c[b] += 1
    return s, c


def two_eclipses(x):
    """Two different dips per orbit mean two stars eclipsing each other.

    Returns (period, phase of the second dip, second / first depth) or None. `x` is in sigmas.
    """
    top = (0.0,)
    for period in np.exp(np.arange(np.log(1.0), np.log(13.0), 2e-4)):
        nb = int(period / CADENCE / 2)                            # one-hour bins
        s, c = _phase_profile(x, period, nb)
        z = np.where(c >= 3, -s / np.sqrt(np.maximum(c, 1)), 0)
        a = int(np.argmax(z))
        far = np.abs((np.arange(nb) - a + nb // 2) % nb - nb // 2) > max(3, 0.1 * nb)
        b = int(np.argmax(np.where(far, z, 0)))
        score = np.hypot(z[a], z[b])
        if z[a] > 12 and z[b] > 8 and score > top[0]:
            top = (score, float(period), ((b - a) % nb) / nb, float((s[b] / c[b]) / (s[a] / c[a])))
    return top[1:] if len(top) > 1 else None


# Looked at by hand; the automatic checks alone do not settle these.
REVIEWED = {
    29986808: dict(period=2.12, phase=0.51, first=0.0041, second=0.0022, ctoi=True, pixels="star", shape="binary"),      # blindspot.vet, 12 sectors of pixels; blindspot.shapenet
    # not this star: blindspot.triple traced the missing light to a faint neighbour 37 arcsec away
    382437243: dict(period=10.4692, phase=0.585, first=0.0019, second=0.0017, ctoi=False, source=382437252),
}


def crowded_times(stars, resid, idx):
    """Per sector: how many stars dip together at each cadence. Real transits do not synchronise."""
    out = {}
    for s in np.unique(stars.sector[idx]):
        r = resid[stars.sector[idx] == s]
        out[int(s)] = (r < -3).sum(0) / np.maximum(np.isfinite(r).sum(0), 1)
    return out


def main(folds, limit=0.01):
    stars, rows = Stars(), []
    every = stars.quiet
    _, _, resid_all = blank(stars, every)
    from .prep import detrend
    crowd = crowded_times(stars, resid_all, every)
    k = METHODS.index("neural")
    for f in folds:
        z = np.load(ARTIFACTS / f"eval_fold{f}.npz"); d0, idx = z["null"], z["null_idx"]
        far = false_alarm_rate(d0[:, k, 0], d0[:, k, 0]) - 1 / (len(idx) + 1)      # rank among the others
        for j in np.flatnonzero(far <= limit):
            i = int(idx[j]); x, _, sigma = detrend(stars.flux[i])
            ep, per = d0[j, k, 1], d0[j, k, 2]
            times = [int(ep)] if per <= 0 else [int(t + 0.5) for t in np.arange(ep, len(x) - 0.5, per)]
            at, depth, hours, edge, disturbed = max((measure(x, sigma, c) for c in times), key=lambda m: (not m[3], m[1]))
            c = crowd[int(stars.sector[i])]
            sync = float(np.nanmax(c[max(0, at - 1):at + 2]) / max(np.nanmedian(c), 1e-3))
            radius = float(np.sqrt(max(depth, 0)) * stars.rad[i] / 0.0091577)
            note = "gap" if edge else "synchronous" if sync > 8 else "disturbed" if disturbed else "binary" if radius > 20 else "open"
            second = two_eclipses(x) if note == "open" else None
            if second or int(stars.tic[i]) in REVIEWED:
                note = "neighbour" if REVIEWED.get(int(stars.tic[i]), {}).get("source") else "binary"
            rows.append(dict(index=i, orbit=[round(v, 3) for v in second] if second else None,
                             review=REVIEWED.get(int(stars.tic[i])), tic=int(stars.tic[i]), sector=int(stars.sector[i]), day=round(at * CADENCE, 2), hours=round(hours, 1),
                             depth=round(depth, 6), radius=round(radius, 1), period=round(float(d0[j, k, 2]) * CADENCE, 3),
                             sync=round(sync, 1), far=round(float(far[j]), 4), tmag=round(float(stars.tmag[i]), 2), note=note))
    rows.sort(key=lambda r: r["far"])
    (ARTIFACTS / "signals.json").write_text(json.dumps(rows, indent=1))
    for r in rows:
        print({q: v for q, v in r.items() if q != "index"})


if __name__ == "__main__":
    main([int(a) for a in sys.argv[1:]] or range(FOLDS))

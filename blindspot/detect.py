"""All detectors behind one interface: a score and the times at which each claims transits."""
import numpy as np
import torch
from numba import njit, prange

from .classical import best_folded, best_single, fold_one, fold_sums, period_grid, single_events, split_nan
from .config import CADENCE, N_CADENCES

METHODS = ("single", "bls", "net", "netfold", "classic", "neural")
# single, bls      : each classical search on its own
# net, netfold     : the network's star-level score, and its cadence logits summed over a period
# classic, neural  : both members of a family together, whichever is more surprised


@njit(cache=True)
def smooth_logits(cad, mask):
    """Three-cadence mean of clipped logits; NaN where there is no data."""
    n = len(cad)
    out = np.full(n, np.nan)
    for i in range(n):
        s, m = 0.0, 0
        for j in range(max(0, i - 1), min(n, i + 2)):
            if mask[j] > 0:
                s += min(max(cad[j], -7.0), 7.0); m += 1
        if m >= 2:
            out[i] = s / m
    return out


@njit(cache=True)
def first_max(x):
    best, at = -np.inf, 0
    for i in range(len(x)):
        if x[i] > best:
            best, at = x[i], i
    return at


@njit(cache=True)
def fold_logits(e, periods, base):
    """Best sum of (logit - base) over folded events. One event is allowed.

    `base` is the network's typical answer to "is this a transit?" on empty sky, so a sum of
    several weak hints can add up to a detection the way folding does for BLS.
    """
    n, d = len(e), e - base
    i = first_max(d)
    best, bt, bp = d[i], float(i), 0.0
    val, ok = split_nan(d)
    S, M = np.empty(n + 1, np.float32), np.empty(n + 1, np.float32)
    for p in periods:
        for k in range(fold_sums(val, ok, p, S, M)):
            if M[k] >= 2 and S[k] > 0 and S[k] > best * np.sqrt(M[k]):
                s, m, _ = fold_one(d, p, k)
                if s / np.sqrt(m) > best:
                    best, bt, bp = s / np.sqrt(m), float(k), p
    return best, bt, bp


@njit(parallel=True, cache=True)
def run_classical(resid, periods):
    out = np.zeros((len(resid), 2, 3))        # method x (score, epoch, period); period 0 = one event
    for i in prange(len(resid)):
        ses = single_events(resid[i])
        a, b = best_single(ses), best_folded(ses, periods)
        out[i, 0, 0], out[i, 0, 1] = a[0], a[1]
        out[i, 1, 0], out[i, 1, 1], out[i, 1, 2] = b[0], b[1], b[2]
    return out


@njit(parallel=True, cache=True)
def run_neural(cad, star, mask, periods, base):
    out = np.zeros((len(cad), 2, 3))
    for i in prange(len(cad)):
        e = smooth_logits(cad[i], mask[i])
        c = fold_logits(e, periods, base)
        out[i, 0, 0], out[i, 0, 1] = star[i], first_max(e)
        out[i, 1, 0], out[i, 1, 1], out[i, 1, 2] = c
    return out


def run_net(net, feats, dev, batch=256):
    net.eval()
    cads, stars = [], []
    with torch.no_grad():
        for i in range(0, len(feats), batch):
            c, s = net(torch.from_numpy(feats[i:i + batch]).to(dev))
            cads.append(c.cpu().numpy()); stars.append(s.cpu().numpy())
    return np.concatenate(cads).astype(np.float64), np.concatenate(stars)


def calibrate(null):
    """Centre and upper spread of each score on quiet validation stars: (4 scores, 2)."""
    q = np.quantile(null[:, :4, 0], (0.5, 0.95), axis=0)
    return np.stack([q[0], q[1] - q[0]], 1)


def add_unions(four, cal):
    """Append `classic` and `neural`: the member that stands out most from quiet stars wins."""
    z = (four[:, :, 0] - cal[:, 0]) / cal[:, 1]
    out = [four]
    for a, b in ((0, 1), (2, 3)):
        w = np.where(z[:, a] >= z[:, b], a, b)
        row = four[np.arange(len(four)), w].copy()
        row[:, 0] = z[np.arange(len(four)), w]
        out.append(row[:, None])
    return np.concatenate(out, 1)


def detect(net, feats, resid, dev, base, cal=None):
    """(n, method, [score, epoch cadence, period in cadences]); four methods without `cal`."""
    cad, star = run_net(net, feats, dev)
    grid = period_grid()
    four = np.concatenate([run_classical(resid, grid),
                           run_neural(cad, star.astype(np.float64), feats[:, 1].astype(np.float64), grid, base)], 1)
    return four if cal is None else add_unions(four, cal)


@njit(cache=True)
def claim_is_right(epoch, period, label, mask, slack=2):
    """Do the claimed times fall on (or within an hour of) real transits?

    Claims that land where there is no data are not judged. Half of the rest must be right, give
    or take one: a search that locks on to half the true period has found the planet, and the odd
    claim at the end of the curve must not disqualify it.
    """
    n = len(label)
    hit = seen = 0
    t = epoch
    while t < n - 0.5:
        i = int(t + 0.5)
        near = data = False
        for j in range(max(0, i - slack), min(n, i + slack + 1)):
            if label[j] > 0:
                near = True
            if mask[j] > 0:
                data = True
        hit += near; seen += data
        if period <= 0:
            break
        t += period
    return hit >= 1 and hit >= 0.5 * (seen - 1)


def located(det, label, mask):
    return np.array([[claim_is_right(det[i, m, 1], det[i, m, 2], label[i], mask[i]) for m in range(det.shape[1])]
                     for i in range(len(det))])

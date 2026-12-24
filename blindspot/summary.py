"""Combine folds: completeness by method, confidence intervals over stars, map cells, real objects."""
import json

import numpy as np

from .config import ARTIFACTS
from .detect import METHODS
from .synth import FOLDS

ALL = METHODS + ("both",)      # both: network and classics side by side, one shared false-alarm budget
P_EDGES = [0.5, 1, 2, 4, 8, 13.5, 20, 30]
R_EDGES = [0.8, 1.2, 1.7, 2.4, 3.4, 4.8, 6.8, 9.6, 16]
ALPHAS = (0.01, 0.02, 0.05)


def load(folds=range(FOLDS)):
    parts, nulls = [], []
    for f, k in enumerate(folds):
        z = np.load(ARTIFACTS / f"eval_fold{k}.npz")
        rows, null, m = z["rows"], z["null"][:, :, 0], len(METHODS)
        # `both` raises an alarm when either family is surprised enough. Its own false-alarm rate is
        # measured on the quiet stars again, so looking twice is paid for.
        pair = [METHODS.index("neural"), METHODS.index("classic")]
        far, ok = rows[:, 5:5 + m], rows[:, 5 + m:5 + 2 * m]
        n = len(null)
        null_far = np.stack([(n - np.searchsorted(np.sort(null[:, k]), null[:, k]) + 1) / (n + 1) for k in pair], 1).min(1)
        two = far[:, pair]
        both = (np.searchsorted(np.sort(null_far), two.min(1), side="right") + 1) / (n + 1)
        hit = np.take_along_axis(ok[:, pair], two.argmin(1)[:, None], 1)[:, 0]
        parts.append(np.column_stack([rows[:, :5], far, both, ok, hit, np.full(len(rows), f)]))
        nulls.append((z["null_idx"], np.column_stack([null, -null_far])))
    r, m = np.concatenate(parts), len(ALL)
    return dict(star=r[:, 0].astype(int), period=r[:, 1], rp=r[:, 2], b=r[:, 3], n=r[:, 4].astype(int),
                far=r[:, 5:5 + m], ok=r[:, 5 + m:5 + 2 * m] > 0, fold=r[:, -1].astype(int), nulls=nulls)


def found(e, alpha):
    return (e["far"] <= alpha) & e["ok"]


def bootstrap(e, alphas, sels, reps=1000, seed=1):
    """Point estimates and replicates, shape (alpha, selection, method[, rep]).

    Whole stars are resampled: injections into one star are not independent. The same draw also
    re-weights the quiet curves that set the thresholds, so their uncertainty is included.
    """
    rng, sels = np.random.default_rng(seed), np.asarray(sels, float)
    point = np.stack([sels @ found(e, a) / sels.sum(1, keepdims=True) for a in alphas])
    num, den = np.zeros((len(alphas), len(sels), len(ALL), reps)), np.zeros((len(sels), reps))
    for f, (stars, null) in enumerate(e["nulls"]):
        q, n = e["fold"] == f, len(stars)
        at = np.searchsorted(stars, e["star"][q]); w = rng.multinomial(n, np.full(n, 1 / n), reps)
        per = np.stack([np.bincount(at, s[q], n) for s in sels]); den += per @ w.T
        for m in range(len(ALL)):
            order = np.argsort(-null[:, m], kind="stable")
            beaten = np.rint(e["far"][q, m] * (n + 1) - 1).astype(int)      # quiet stars scoring at least as high
            cum = np.concatenate([np.zeros((reps, 1), int), np.cumsum(w[:, order], 1)], 1)
            ok = e["ok"][q, m]
            for i, a in enumerate(alphas):
                # largest rank still under the threshold in every replicate
                last = ((cum + 1) / (n + 1) <= a).sum(1) - 1
                # table: for each star and rank, how many located injections sit at that rank or above
                for j, s in enumerate(sels):
                    keep = ok & (s[q] > 0)
                    t = np.zeros((n, n + 1)); np.add.at(t, (at[keep], beaten[keep]), 1)
                    c = np.cumsum(t, 1)
                    num[i, j, m] += np.where(last >= 0, np.einsum("rs,sr->r", w, c[:, np.maximum(last, 0)]), 0)
    return point, num / den[:, None, :]


def groups(e):
    return [np.ones(len(e["n"])), e["n"] == 1, e["n"] == 2, (e["n"] > 2) & (e["n"] < 6), e["n"] > 5]


if __name__ == "__main__":
    import sys
    folds = [int(a) for a in sys.argv[1:]] or range(FOLDS)
    e = load(folds)
    print("injections", len(e["star"]), "stars", len(np.unique(e["star"])), "| methods", METHODS)
    point, boot = bootstrap(e, ALPHAS, groups(e))
    lo, hi = np.percentile(boot, [2.5, 97.5], -1)
    for i, a in enumerate(ALPHAS):
        for j, name in enumerate(("all", "1 transit", "2", "3-5", "6+")):
            print(f"FAR {a:.0%} {name:9s} " + "  ".join(f"{k} {point[i, j, m]:.3f} [{lo[i, j, m]:.3f},{hi[i, j, m]:.3f}]" for m, k in enumerate(ALL)))
    n = METHODS.index("neural")
    for i, a in enumerate(ALPHAS):
        c = max((0, 1, 4), key=lambda m: point[i, 0, m])
        for j, name in ((0, "all"), (1, "1 transit"), (4, "6+")):
            d = np.percentile(boot[i, j, n] - boot[i, j, c], [2.5, 97.5])
            print(f"FAR {a:.0%} neural - {METHODS[c]} {name}: {point[i, j, n] - point[i, j, c]:+.3f} [{d[0]:+.3f},{d[1]:+.3f}]")
    objs = [o for k in folds for o in json.loads((ARTIFACTS / f"real_fold{k}.json").read_text())]
    for role in ("planet", "false_positive"):
        s = [o for o in objs if o["role"] == role]
        print(role, len(s), {m: round(float(np.mean([o["far"][m] <= 0.02 and o["located"][m] for o in s])), 3) for m in METHODS})

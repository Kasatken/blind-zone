"""How many planets are really there? The share a search misses is known from hidden planets, so the count can be repaired.

  python -m blindspot.count      # -> artifacts/count.json

First on the planets we hid ourselves, where the answer is known. Then on real ones: confirmed planets that the network
finds again in one sector, divided by what it misses and by the chance that an orbit is seen edge-on at all.
"""
import csv, json

import numpy as np

from .config import ARTIFACTS, CATALOGS, SECTORS, SEED
from .detect import METHODS
from .evaluate import result
from .fetch import bright_ids, sector_ids
from .synth import FOLDS, Stars, count_transits
from .transit import duration_days, scaled_axis

ALPHA, LEAST = 0.02, 0.10                                    # below this share of found planets nothing can be repaired
SIZES = (1.7, 2.4, 3.4, 4.8, 6.8, 9.6, 16.0)
NAMES = ("1.7-2.4", "2.4-3.4", "3.4-4.8", "4.8-6.8", "6.8-9.6", "9.6-16")
ORBITS = (0.5, 2.0, 4.0, 8.0, 13.5, 30.0)
REAL = dict(hot_jupiters=((0.8, 10.0), (8.0, 25.0)), hot_saturns=((0.8, 10.0), (4.8, 8.0)), neptunes=((0.8, 10.0), (2.4, 4.8)))


def hidden():
    k, out = METHODS.index("neural"), []
    for f in range(FOLDS):
        r = np.load(result("eval", f))["rows"]
        out.append(np.column_stack([r[:, 0], r[:, 1], r[:, 2], (r[:, 5 + k] <= ALPHA) & (r[:, 5 + len(METHODS) + k] > 0)]))
    return np.concatenate(out)


def cells(period, radius):
    return (np.digitize(period, ORBITS) - 1) * (len(SIZES) - 1) + np.digitize(radius, SIZES) - 1


def rehearsal(h, reps=300, total=400, seed=SEED):
    """Half of the stars tell how much is missed, the other half is the sky. Nature likes small planets: so does this sky."""
    rng, n = np.random.default_rng(seed), (len(SIZES) - 1) * (len(ORBITS) - 1)
    h = h[(h[:, 2] >= SIZES[0]) & (h[:, 2] < SIZES[-1])]
    c, size = cells(h[:, 1], h[:, 2]), np.digitize(h[:, 2], SIZES) - 1
    stars, rows = np.unique(h[:, 0]), []
    for _ in range(reps):
        here = np.isin(h[:, 0], rng.permutation(stars)[:len(stars) // 2])
        tried, got = np.bincount(c[~here], minlength=n), np.bincount(c[~here], h[~here, 3], n)
        share = got / np.maximum(tried, 1)
        w = h[here, 2] ** rng.uniform(-3, 0) * h[here, 1] ** rng.uniform(-0.5, 0.5)       # a different nature every time
        i = np.flatnonzero(here)[rng.choice(here.sum(), total, p=w / w.sum())]
        truth, seen = np.bincount(size[i], minlength=len(NAMES)), np.bincount(c[i], h[i, 3], n)
        ok = share >= LEAST
        fixed = np.where(ok, seen / np.maximum(share, LEAST), 0)
        spread = [np.where(ok, rng.poisson(seen) / np.maximum(rng.binomial(tried, share) / np.maximum(tried, 1), LEAST / 2), 0) for _ in range(200)]
        by = lambda v: np.bincount(np.arange(n) % len(NAMES), v, len(NAMES))
        lo, hi = np.percentile([by(s) for s in spread], [2.5, 97.5], 0)
        whole = by(ok & (np.bincount(c[i], minlength=n) > 0)) == by(np.bincount(c[i], minlength=n) > 0)      # every occupied cell can be repaired
        rows.append(np.stack([truth, by(seen), by(fixed), lo, hi, whole]))
    r = np.array(rows); out = []
    for k, name in enumerate(NAMES):
        good = r[:, 5, k] > 0
        out.append(dict(size=name, usable=float(good.mean()), hidden=float(r[:, 0, k].mean()), found=float(r[:, 1, k].mean()),
                        repaired=float(r[good, 2, k].mean()) if good.any() else None, true=float(r[good, 0, k].mean()) if good.any() else None,
                        covered=float(((r[good, 3, k] <= r[good, 0, k]) & (r[good, 0, k] <= r[good, 4, k])).mean()) if good.any() else None))
    return out


def dwarfs(stars):
    small = (stars.rad >= 0.3) & (stars.rad <= np.where(np.isfinite(stars.logg), 2.0, 1.6))
    return small & ~(stars.logg < 3.9) & np.isfinite(stars.teff)


def survey(stars):
    """Bright dwarfs the planets were drawn from: their number, and a random sample of them (our quiet stars)."""
    star, total, lists = dwarfs(stars), 0.0, {}
    for s in SECTORS:
        lists[s] = set(bright_ids(s)) & sector_ids(s)
        q = (stars.role == "quiet") & (stars.sector == s)
        total += len(lists[s]) * star[q].mean()
    return total, lists, star


def chance(stars, period, rng, size=400):
    """Averages over sample stars: orbit seen edge-on, and at least one transit falling on data."""
    i = rng.choice(stars.quiet, size); edge, seen = 0.0, 0.0
    for j in i:
        m, r = float(stars.mass[j]), float(stars.rad[j])
        edge += min(1.0, 1 / scaled_axis(period, m, r)); d = duration_days(period, 8.0, 0.3, m, r)
        seen += count_transits(stars.flux[j], rng.uniform(0, period), period, d) >= 1
    return edge / size, seen / size


def sky(h, stars):
    rng = np.random.default_rng(SEED); total, lists, star = survey(stars)
    with open(CATALOGS / "toi.csv") as f:
        status = {r["toi"]: r["tfopwg_disp"] for r in csv.DictReader(f)}
    at = {(int(t), int(s)): i for i, (t, s) in enumerate(zip(stars.tic, stars.sector))}
    found = [o for f in range(FOLDS) for o in json.loads(result("real", f).read_text()) if o["role"] == "planet" and o["far"]["neural"] <= ALPHA and o["located"]["neural"]]
    found = [o for o in found if o["tic"] in lists[o["sector"]] and star[at[o["tic"], o["sector"]]]]
    out = dict(stars=round(total), sample=len(stars.quiet), classes={})
    for name, ((p0, p1), (r0, r1)) in REAL.items():
        here = [o for o in found if p0 <= o["period"] < p1 and r0 <= o["radius"] < r1]
        weight, known = [], 0
        for o in here:
            near = (np.abs(np.log(h[:, 1] / o["period"])) < 0.35) & (np.abs(np.log(h[:, 2] / min(o["radius"], 15.0))) < 0.2)
            edge, seen = chance(stars, o["period"], rng)
            weight.append(1 / (h[near, 3].mean() * edge * seen)); known += status.get(o["toi"]) == "KP"
        w = np.array(weight)
        # few planets: the count itself is the main uncertainty
        draws = np.array([(w * rng.poisson(1, len(w))).sum() for _ in range(4000)]) if len(w) else np.zeros(1)
        out["classes"][name] = dict(period=[p0, p1], radius=[r0, r1], found=len(here), known_before_tess=known, mean_weight=float(w.mean()) if len(w) else None,
                                    really=float(w.sum()), per_100=float(100 * w.sum() / total), interval=[float(100 * v / total) for v in np.percentile(draws, [2.5, 97.5])],
                                    objects=[o["toi"] for o in here])
    return out


def main():
    h, stars = hidden(), Stars()
    out = dict(rehearsal=rehearsal(h), sky=sky(h, stars))
    (ARTIFACTS / "count.json").write_text(json.dumps(out, indent=1))
    for r in out["rehearsal"]:
        print("{size:8s} hidden {hidden:6.1f} found {found:6.1f}".format(**r), "repaired {repaired:6.1f} (true {true:6.1f}) covered {covered:.0%} usable {usable:.0%}".format(**r) if r["repaired"] is not None else "cannot be repaired")
    print("bright dwarfs:", out["sky"]["stars"])
    for k, v in out["sky"]["classes"].items():
        print(f"{k:13s} found {v['found']:3d} (known before TESS {v['known_before_tess']}), really about {v['really']:.0f}: {v['per_100']:.2f}% of stars [{v['interval'][0]:.2f}, {v['interval'][1]:.2f}]")


if __name__ == "__main__":
    main()

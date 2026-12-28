"""Third stage, synthetic examples: planets and pairs of stars hidden in the light of real stars.

  python -m blindspot.eclipse 24000        # cache/synthetic.npz

A pair of stars can look much like a planet when a third star dilutes it, when the eclipse is grazing, or when both
eclipses are nearly equal and the catalogue lists half of the true period. All three are drawn on purpose.
"""
import json, sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from numba import njit

from .config import CACHE, CADENCE, N_CADENCES, SEED
from .shape import CHOSEN, load, portrait, ephemeris
from .transit import R_EARTH, SUPERSAMPLE, blocked, duration_days, limb_darkening, scaled_axis, stellar_mass, transit_curve
from .vet import toi_rows

OUT = CACHE / "synthetic.npz"


@njit(cache=True)
def eclipses(n, t0, period, k, b, a, glow, u1, u2, shift, bulge):
    """Two stars on a circular orbit: radius ratio k, surface brightness ratio `glow`, separation a and impact b in radii of
    the first star. `shift` moves the second eclipse off half an orbit, `bulge` is the wave from tidally stretched stars."""
    out, cosi = np.ones(n), b / a
    first = 1 / (1 + k * k * glow)                                     # share of the light from the first star
    for i in range(n):
        s = 0.0
        for j in range(SUPERSAMPLE):
            t = i * CADENCE + ((j + 0.5) / SUPERSAMPLE - 0.5) * CADENCE
            ph = 2 * np.pi * (t - t0) / period
            v = 1.0 - bulge * np.cos(2 * ph)
            if np.cos(ph) > 0:
                v -= first * blocked(a * np.sqrt(np.sin(ph) ** 2 + (cosi * np.cos(ph)) ** 2), k, u1, u2)
            ps = ph - np.pi - 2 * np.pi * shift
            if glow > 0 and np.cos(ps) > 0:
                v -= (1 - first) * blocked(a * np.sqrt(np.sin(ps) ** 2 + (cosi * np.cos(ps)) ** 2) / k, 1 / k, u1, u2)
            s += v
        out[i] = s / SUPERSAMPLE
    return out


def eclipse_days(period, k, b, a):
    return period / np.pi * np.arcsin(min(1.0, np.sqrt(max((1 + k) ** 2 - b * b, 0)) / a / np.sqrt(max(1 - (b / a) ** 2, 1e-9))))


def draw(rng, star):
    """One example: (is it a planet, light curve, catalogue period, epoch, duration), or None if it is out of range."""
    radius, teff = star[0] if star[0] > 0 else 1.0, star[1] if star[1] > 0 else 5700.0
    mass = float(np.clip(stellar_mass(star[2], radius) if np.isfinite(star[2]) else radius ** 1.1, 0.2, 4))
    u1, u2 = limb_darkening(teff); u1 += rng.normal(0, 0.05)
    period = float(np.exp(rng.uniform(np.log(0.6), np.log(20)))); epoch = rng.uniform(0, period)
    depth = np.exp(rng.uniform(np.log(3e-4), np.log(3e-2)))
    if rng.random() < 0.5:
        b = rng.uniform(0, 1); rp = float(np.clip(depth ** 0.5 * radius / R_EARTH, 0.7, 22)); k = rp * R_EARTH / radius
        f = transit_curve(N_CADENCES, epoch, period, rp, b * (1 + k if rng.random() < 0.1 else 1), mass, radius, u1, u2)
        if rng.random() < 0.3:                                         # hot giants reflect and glow a little
            f = f + rng.uniform(0, 0.02) * (1 - f.min()) * np.cos(2 * np.pi * (np.arange(N_CADENCES) * CADENCE - epoch) / period + np.pi)
        return True, f, period, epoch, duration_days(period, rp, b, mass, radius)
    r1 = float(np.exp(rng.uniform(np.log(0.4), np.log(2.2)))) if rng.random() < 0.6 else radius      # often another star in the same pixel
    k, m1 = rng.uniform(0.12, 1.1), r1 ** 1.1
    a = scaled_axis(period, m1 * (1 + k), r1)
    if a < 1.3 * (1 + k):
        return None
    b, glow = rng.uniform(0, 1 + 0.9 * k), rng.uniform(0, 1) ** rng.choice([0.5, 1, 3])
    twin = glow > 0.75 and rng.random() < 0.6                          # nearly equal eclipses listed with half the period
    shift = 0.0 if twin or rng.random() < 0.7 else rng.normal(0, 0.08)
    f = eclipses(N_CADENCES, epoch, period, k, b, a, glow, u1, u2, shift, rng.uniform(0, 0.03) * (3 / a) ** 3 * rng.integers(0, 2)) - 1
    deep = -f.min()
    if deep < 1e-4:
        return None
    f = 1 + f * min(1.0, depth / deep)                                 # light of other stars fills the dip up
    return False, f, period / 2 if twin else period, epoch, eclipse_days(period, k, b, a)


def _batch(job):
    seed, count, stars = job
    rng, out = np.random.default_rng(seed), []
    while len(out) < count:
        q, eph = stars[rng.integers(len(stars))]
        c = load(q["tic"], int(rng.choice(q["sectors"])))
        if c is None:
            continue
        flux, t0, star = c
        t = t0 + np.arange(len(flux)) * CADENCE
        flux = np.where(np.abs((t - eph[1] + eph[0] / 2) % eph[0] - eph[0] / 2) < 0.8 * eph[2] + CADENCE, np.nan, flux)     # its own signal goes
        if np.isfinite(flux).sum() < 400:
            continue
        s = draw(rng, star)
        if s is None or not s[4] > 0.6 * CADENCE:
            continue
        planet, f, period, epoch, dur = s
        dur = float(np.clip(dur * np.exp(rng.normal(0, 0.12)), 1.2 * CADENCE, 0.3 * period))                              # catalogues are not exact
        v = portrait((flux * f).astype(np.float32), 0.0, period * (1 + rng.normal(0, 1e-4)), epoch + rng.normal(0, 0.1) * dur, dur, star)
        if v:
            out.append((planet, *v))
    return out


def main(total, workers=8, block=250):
    known = toi_rows()
    stars = [(q, ephemeris(known[q["toi"]])) for q in json.loads(CHOSEN.read_text()) if not q["test"]]
    stars = [(q, e) for q, e in stars if any(load(q["tic"], s) for s in q["sectors"])]
    with ProcessPoolExecutor(workers) as ex:
        rows = [r for g in ex.map(_batch, [(SEED + 1000 + i, block, stars) for i in range(total // block)]) for r in g]
    np.savez_compressed(OUT, planet=[r[0] for r in rows], close=np.stack([r[1] for r in rows]), orbit=np.stack([r[2] for r in rows]), plain=np.stack([r[3] for r in rows]))
    print("synthetic:", len(rows), "planets", sum(r[0] for r in rows), "from", len(stars), "stars")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 24_000)

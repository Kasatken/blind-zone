"""Third stage, data: is it a planet or two stars? Light curves of catalogued objects folded into portraits of their dips.

  python -m blindspot.shape select          # training stars from the ExoFOP list, none of them among the test objects
  python -m blindspot.shape download yes    # about 390 MB to transfer, small extracts stay in cache/curves
  python -m blindspot.shape portraits       # cache/portraits.npz
"""
import csv, io, json, re, sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np
from astropy.io import fits
from numba import njit

from .config import CACHE, CADENCE, N_CADENCES
from .prep import local_trend
from .transit import R_EARTH, duration_days, stellar_mass
from .vet import MIRROR, ask, real_objects, toi_rows

EXOFOP = "https://exofop.ipac.caltech.edu/tess/download_toi.php?sort=toi&output=csv"
LIST, CURVES, CHOSEN, OUT = CACHE / "exofop_toi.csv", CACHE / "curves", CACHE / "shape_stars.json", CACHE / "portraits.npz"
CLOSE, WIDE = 41, 121                     # points of the close-up (two durations either side) and of the whole orbit
NOTES = (("neighbour", r"\bn[pe]?eb|nearby|centroid|offset|off.?target|contamin|npc|other star|neighbor"),
         ("binary", r"\beb\b|seb|binary|sb[12]|v-?shape|odd.?even|secondary|eclips"), ("variable", r"variab|stellar|pulsat|rotation|systematic|scattered"))


def note(text):
    """What astronomers wrote about a false positive, in one word."""
    return next((k for k, p in NOTES if re.search(p, text.lower())), "other")


def url_for(tic, sector):
    t = f"{tic:016d}"
    return f"{MIRROR}/s{sector:04d}/target/{t[:4]}/{t[4:8]}/{t[8:12]}/{t[12:]}/hlsp_tess-spoc_tess_phot_{t}-s{sector:04d}_tess_v1_lc.fits"


def select():
    """Same rules as for the test objects, but other stars and any 30-minute sector (1-26)."""
    if not LIST.exists():
        LIST.write_bytes(ask(EXOFOP)[1])
    test, known, by = {o["tic"]: o for o in real_objects()}, toi_rows(), {}
    with open(LIST) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        by.setdefault(int(r["TIC ID"]), []).append(r)
    out = []
    for tic, rs in by.items():
        kinds = {r["TFOPWG Disposition"] for r in rs}
        role = "planet" if kinds & {"KP", "CP"} else "false_positive" if kinds <= {"FP"} else None
        good = [r for r in rs if r["TFOPWG Disposition"] in ("KP", "CP", "FP") and float((known.get(r["TOI"]) or {}).get("pl_orbper") or 0) > 0 and known[r["TOI"]]["pl_trandurh"]]
        if tic in test:
            main = next((r for r in rs if r["TOI"] == test[tic]["toi"]), None)
            out.append(dict(tic=tic, toi=test[tic]["toi"], role=test[tic]["role"], sectors=[test[tic]["sector"]], test=True, note=note(main["Comments"]) if main else "other"))
        elif role and good:
            main = max(good, key=lambda r: float(r["Depth (ppm)"] or 0))
            s = [int(x) for x in main["Sectors"].split(",") if x.strip().isdigit() and int(x) <= 26]
            if s and float(main["TESS Mag"]) < 14:
                out.append(dict(tic=tic, toi=main["TOI"], role=role, sectors=s, test=False, note=note(main["Comments"])))
    CHOSEN.write_text(json.dumps(out))
    print(Counter((q["test"], q["role"]) for q in out), "files to look for:", sum(len(q["sectors"]) for q in out))


def extract(job):
    tic, sector = job
    p = CURVES / f"{tic}_s{sector:04d}.npz"
    if p.exists():
        return "cached"
    _, body = ask(url_for(tic, sector))
    if body is None:
        return "404"
    if not body.startswith(b"SIMPLE") or len(body) % 2880:
        return "broken"
    with fits.open(io.BytesIO(body), memmap=False) as h:
        head, d = h[0].header, h[1].data
        t, f, c, q = (np.asarray(d[k], float) for k in ("TIME", "PDCSAP_FLUX", "CADENCENO", "QUALITY"))
    ok, i = np.isfinite(t) & np.isfinite(f) & (q == 0), (c - c[0]).astype(int)
    ok &= i < N_CADENCES
    if ok.sum() < 300 or not np.median(f[ok]) > 0:
        return "empty"
    x = np.full(N_CADENCES, np.nan, np.float32); x[i[ok]] = f[ok] / np.median(f[ok])
    num = lambda k: float(head[k]) if isinstance(head.get(k), (int, float)) else np.nan
    tmp = p.with_suffix(".part.npz")
    np.savez_compressed(tmp, flux=x, t0=np.median(t[ok] - i[ok] * CADENCE), star=[num(k) for k in ("RADIUS", "TEFF", "LOGG", "TESSMAG")])
    tmp.rename(p)
    return "ok"


def download(workers=16):
    CURVES.mkdir(parents=True, exist_ok=True)
    jobs, stats = [(q["tic"], s) for q in json.loads(CHOSEN.read_text()) for s in q["sectors"]], Counter()
    with ThreadPoolExecutor(workers) as ex:
        for k, r in enumerate(ex.map(extract, jobs), 1):
            stats[r] += 1
            if k % 400 == 0 or k == len(jobs):
                print(f"{k}/{len(jobs)} {dict(stats)}", flush=True)


@njit(cache=True)
def smooth(u, y, grid, width, sigma):
    """Gaussian-weighted means of the points (u, y) at `grid`, and their errors; empty places get zero and a huge error."""
    out, err = np.zeros(len(grid)), np.full(len(grid), 1e3)
    for g in range(len(grid)):
        a = b = c = 0.0
        for i in range(len(u)):
            d = (u[i] - grid[g]) / width
            if abs(d) < 3:
                w = np.exp(-0.5 * d * d); a += w; b += w * y[i]; c += w * w
        if a > 0.3:
            out[g], err[g] = b / a, sigma * np.sqrt(c) / a
    return out, err


def flatten(flux, u, duration):
    """Residual light after removing slow changes; the dips at u = 0 do not take part in the trend."""
    x = flux.astype(float).copy(); hide = np.abs(u) < 1.2 * duration + CADENCE
    x[hide] = np.nan
    if np.isfinite(x).sum() < 100:
        return None
    trend = local_trend(x, max(24, int(1.5 * duration / CADENCE)))
    ok = np.isfinite(trend); i = np.arange(len(x))
    return flux / np.interp(i, i[ok], trend[ok]) - 1


def portrait(flux, t0, period, epoch, duration, star):
    """Everything the third stage sees: (close-ups 8 x CLOSE, orbit 2 x WIDE, plain numbers), or None.

    Close-ups are scaled by depth and duration, so only the shape is left: all dips, odd ones, even ones, the strongest
    second dip elsewhere on the orbit; then the errors of the same four.
    """
    t = t0 + np.arange(len(flux)) * CADENCE
    fold = lambda e, p: (t - e + p / 2) % p - p / 2
    y = flatten(flux, fold(epoch, period), duration)
    if y is None:
        return None
    seen = np.isfinite(y)
    best = (-np.inf, 0.0)                                              # catalogue times drift over the years: look nearby
    for shift in np.linspace(-1, 1, 21) * (0.6 * duration + CADENCE):
        u = fold(epoch + shift, period); a, b = seen & (np.abs(u) < 0.35 * duration + 0.25 * CADENCE), seen & (np.abs(u) > 0.8 * duration) & (np.abs(u) < 1.6 * duration + CADENCE)
        if a.sum() and b.sum() > 2:
            best = max(best, ((y[b].mean() - y[a].mean()) * a.sum() ** 0.5, shift))
    epoch += best[1]
    u = fold(epoch, period); out = seen & (np.abs(u) > duration)
    if out.sum() < 50:
        return None
    y = y - np.median(y[out]); sigma = 1.4826 * np.median(np.abs(y[out])) + 1e-9
    out &= y < 6 * sigma; seen &= y < 8 * sigma                        # flares and glitches only go up
    middle = seen & (np.abs(u) < 0.25 * duration + 0.25 * CADENCE)
    if middle.sum() < 1:
        return None
    depth = -y[middle].mean(); err = sigma / middle.sum() ** 0.5
    if depth < 3 * err:
        return None                                                    # nothing to look at
    x, w = np.linspace(-2, 2, CLOSE) * duration, max(0.07 * duration, 0.35 * CADENCE)
    number = np.round((t - epoch) / period).astype(int)
    views = [smooth(u[m], y[m], x, w, sigma) for m in (seen, seen & (number % 2 == 0), seen & (number % 2 == 1))]
    dips = [(m.sum(), -y[m].mean() if m.any() else 0.0) for m in (middle & (number % 2 == 0), middle & (number % 2 == 1))]
    odd = (dips[0][1] - dips[1][1]) / (sigma * (1 / dips[0][0] + 1 / dips[1][0]) ** 0.5) if min(d[0] for d in dips) else 0.0
    second = (0.0, 0.5, 0.0)                                           # significance, phase, depth
    for phase in np.arange(0.12, 0.881, max(0.01, 0.2 * duration / period)):
        m = seen & (np.abs(fold(epoch + phase * period, period)) < 0.35 * duration + 0.25 * CADENCE)
        if m.sum() >= 2:
            d = -y[m].mean(); second = max(second, (d / sigma * m.sum() ** 0.5, phase, d))
    views.append(smooth(fold(epoch + second[1] * period, period)[seen], y[seen], x, w, sigma))
    close = np.array([v[0] for v in views] + [v[1] for v in views]) / depth
    orbit = np.array(smooth(((u / period + 0.25) % 1)[seen], y[seen], np.linspace(0, 1, WIDE), max(0.6 / WIDE, 0.35 * CADENCE / period), sigma)) / depth
    radius, teff, logg = star[0] if star[0] > 0 else 1.0, star[1] if star[1] > 0 else 5700.0, star[2]
    mass = float(np.clip(stellar_mass(logg, radius) if np.isfinite(logg) else radius ** 1.1, 0.1, 5))
    usual = duration_days(period, 1.0, 0.0, mass, radius)
    plain = [np.log10(depth), np.log10(depth / err), np.log10(period), np.log10(duration), np.log10(max(radius * depth ** 0.5 / R_EARTH, 0.1)), np.log10(duration / usual),
             np.log10(radius), teff / 5000, np.clip(abs(odd), 0, 30) ** 0.5, np.clip(second[0], 0, 100) ** 0.5, np.clip(second[2] / depth, 0, 1.5), abs(second[1] - 0.5)]
    return np.clip(close, -3, 3).astype(np.float32), np.clip(orbit, -3, 3).astype(np.float32), np.array(plain, np.float32)


PLAIN = ("depth", "signal to noise", "period", "duration", "radius if planet", "duration / expected", "star radius", "star temperature",
         "odd-even", "second dip significance", "second dip / first", "second dip off half-orbit")


def load(tic, sector):
    p = CURVES / f"{tic}_s{sector:04d}.npz"
    if not p.exists():
        return None
    z = np.load(p)
    return z["flux"], float(z["t0"]), z["star"]


def ephemeris(row):
    return float(row["pl_orbper"]), float(row["pl_tranmid"]) - 2457000, float(np.clip(float(row["pl_trandurh"]) / 24, 1.2 * CADENCE, 0.3 * float(row["pl_orbper"])))


def _star(q, row):
    out = []
    for s in q["sectors"]:
        c = load(q["tic"], s)
        v = portrait(c[0], c[1], *ephemeris(row), c[2]) if c else None
        if v:
            out.append((q["tic"], s, v))
    return out


def portraits(workers=8):
    stars, known = json.loads(CHOSEN.read_text()), toi_rows()
    with ProcessPoolExecutor(workers) as ex:
        got = list(ex.map(_star, stars, [known[q["toi"]] for q in stars], chunksize=8))
    rows = [(q, *r) for q, g in zip(stars, got) for r in g]
    np.savez_compressed(OUT, tic=[r[1] for r in rows], sector=[r[2] for r in rows], toi=[r[0]["toi"] for r in rows], planet=[r[0]["role"] == "planet" for r in rows],
                        test=[r[0]["test"] for r in rows], note=[r[0]["note"] for r in rows], close=np.stack([r[3][0] for r in rows]),
                        orbit=np.stack([r[3][1] for r in rows]), plain=np.stack([r[3][2] for r in rows]))
    print("portraits:", Counter(("test" if r[0]["test"] else "train", r[0]["role"]) for r in rows),
          "| stars:", Counter(("test" if q["test"] else "train", q["role"]) for q, g in zip(stars, got) if g))


if __name__ == "__main__":
    if sys.argv[1:] in (["select"], ["portraits"]):
        {"select": select, "portraits": lambda: portraits()}[sys.argv[1]]()
    elif sys.argv[1:] == ["download", "yes"]:
        download()
    else:
        raise SystemExit(__doc__)

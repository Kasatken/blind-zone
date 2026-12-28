"""Research note: the eclipsing binary Gaia DR3 5288119487531311232 repeats every 10.47 days, not 3.29.

  python -m blindspot.note          # after blindspot.triple; writes note/figure.pdf, figure.png, figure_data.csv, checks.json

Two checks that know nothing about our period, and the figure:
  blind()   box least squares on three separate sets of TESS sectors
  chance()  how often a random period and phase explain the old Gaia measurements as well as ours
"""
import csv, json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import triple
from .config import ARTIFACTS, CADENCE, ROOT
from .prep import WINDOW, local_trend

OUT = ROOT / "note"
PERIOD, SECOND = 10.46921, 0.5849715446857154                     # days; phase of the second eclipse
EPOCH = 2883.0317                                      # BTJD of a first eclipse, near the middle of the data
SETS = {"sectors 1-13": (1, 13), "sectors 27-39": (27, 39), "sectors 61-98": (61, 98)}
NOISE = 0.0045                                         # scatter of the Gaia measurements outside eclipses


def hours(t, second=False, period=PERIOD, epoch=EPOCH):
    """Hours from the nearest predicted eclipse."""
    return ((t - epoch - second * SECOND * period + period / 2) % period - period / 2) * 24


def tess():
    """All sectors: BTJD and relative flux. The slow trend is taken outside the eclipses only."""
    T, Y = [], []
    for _, t, f in triple.load():
        inside = np.minimum(np.abs(hours(t)), np.abs(hours(t, True))) < 5
        i = np.round((t - t[0]) / CADENCE).astype(int)
        x = np.full(i[-1] + 1, np.nan); x[i[~inside]] = f[~inside]
        trend = local_trend(x, WINDOW); good = np.flatnonzero(np.isfinite(trend))
        r = f / np.interp(np.arange(len(x)), good, trend[good])[i]
        s = 1.4826 * np.median(np.abs(r[~inside] - 1))
        ok = np.abs(r - 1) < np.where(inside, 12, 5) * s
        T.append(t[ok]); Y.append(r[ok])
    t, y = np.concatenate(T), np.concatenate(Y)
    return t, y / np.median(y)


def gaia():
    """Gaia DR3 epoch photometry of the binary: BTJD, G magnitude, error."""
    with open(triple.RAW.parent / "gaia" / "epoch_photometry.csv") as f:
        rows = [r for r in csv.DictReader(f) if r["g_transit_mag"] not in ("", "null", "NaN") and r["variability_flag_g_reject"] == "false"]
    col = lambda k: np.array([float(r[k]) for r in rows])
    return col("g_transit_time") - 1802.5, col("g_transit_mag"), 1.0857 / col("g_transit_flux_over_error")


def search(curves, shortest=1.5, longest=28.0):
    """Strongest period of a box-shaped dip. The detrending here does not know where the eclipses are."""
    from astropy.timeseries import BoxLeastSquares
    T, Y = [], []
    for _, t, f in curves:
        r = f / triple.local_trend_of(t, f); s = 1.4826 * np.nanmedian(np.abs(r - 1))
        ok = np.isfinite(r) & (r - 1 < 4 * s) & (r - 1 > -8 * s)
        T.append(t[ok]); Y.append(r[ok])
    t, y = np.concatenate(T), np.concatenate(Y)
    periods = 1 / np.arange(1 / longest, 1 / shortest, 0.2 / np.ptp(t) / 3)[::-1]
    power = BoxLeastSquares(t, y).power(periods, [0.16, 0.25], oversample=4)
    return float(periods[np.argmax(power.depth_snr)])


def _set(limits):
    return search([c for c in triple.load() if limits[0] <= c[0] <= limits[1]])


def blind():
    with ProcessPoolExecutor(3) as pool:
        return dict(zip(SETS, pool.map(_set, SETS.values())))


def chance(t, y, gt, gm, trials=200_000, seed=1):
    """Misfit of the Gaia points for our ephemeris and for random ones with periods of 9-12 days."""
    mid = (np.arange(500) + 0.5) / 500
    k = np.minimum((((t - EPOCH) / PERIOD) % 1 * 500).astype(int), 499)
    profile = np.bincount(k, 1 - y, 500) / np.bincount(k, minlength=500)
    at = EPOCH + mid * PERIOD
    profile[np.minimum(np.abs(hours(at)), np.abs(hours(at, True))) > 4.5] = 0
    drop = 1 - 10 ** (-0.4 * (gm - np.median(gm)))

    def misfit(period, shift):
        m = np.interp(((gt - EPOCH) / period + shift) % 1, mid, profile, period=1)
        m = m * max((m * drop).sum() / max((m * m).sum(), 1e-12), 0)          # one free factor: dilution
        return float((((drop - m) / np.hypot(NOISE, 0.12 * m)) ** 2).sum())

    rng = np.random.default_rng(seed)
    ours, other = misfit(PERIOD, 0), np.array([misfit(rng.uniform(9, 12), rng.uniform()) for _ in range(trials)])
    return dict(points=len(gm), ours=ours, no_eclipses=float(((drop / NOISE) ** 2).sum()), best_random=float(other.min()), trials=trials, as_good=int((other <= ours).sum()))


def figure(t, y, gt, gm, ge):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    blue, orange, grid = "#257de0", "#f47230", "#e6e6e6"
    plt.rcParams.update({"font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 11, "text.color": "#191919", "axes.labelcolor": "#191919",
                         "xtick.color": "#666666", "ytick.color": "#666666", "axes.edgecolor": "#bbbbbb", "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .8})
    mmag, base, rows = -2500 * np.log10(y), np.median(gm), []

    def style(ax):
        ax.grid(axis="y", color=grid, lw=.8); ax.set_axisbelow(True); ax.tick_params(length=0)

    def folded(ax, period, epoch, text, tag, n=400):
        k = np.minimum((((t - epoch) / period) % 1 * n).astype(int), n - 1); c = np.bincount(k, minlength=n)
        mean = np.bincount(k, mmag, n) / c; err = np.sqrt(np.maximum(np.bincount(k, mmag ** 2, n) / c - mean ** 2, 0) / c)
        phase = (np.arange(n) + .5) / n
        p, i = np.concatenate([phase - 1, phase, phase + 1]), np.tile(np.arange(n), 3)
        m = (p >= -.25) & (p <= 1.25); p, i = p[m], i[m]
        style(ax); ax.errorbar(p, mean[i], err[i], fmt="o", ms=2.6, color=orange, mec="none", elinewidth=.6)
        ax.set_xlim(-.25, 1.25); ax.set_ylim(2.6, -.5); ax.set_ylabel("TESS (mmag)"); ax.set_title(f"({tag}) {text}", loc="left", fontsize=10.5)
        rows.extend((tag, round(q, 5), round(a, 4), round(b, 4)) for q, a, b in zip(phase, mean, err))

    fig = plt.figure(figsize=(8, 8.6)); g = fig.add_gridspec(3, 2, height_ratios=(1, 1, 1.45), hspace=.42, wspace=.07)
    a, b, c = fig.add_subplot(g[0, :]), fig.add_subplot(g[1, :]), fig.add_subplot(g[2, 0]); d = fig.add_subplot(g[2, 1], sharey=c)
    folded(a, PERIOD, EPOCH, f"TESS folded with P = {PERIOD} d", "a")
    folded(b, triple.LISTED, triple.LISTED_EPOCH, f"TESS folded with the Gaia DR3 period, P = {triple.LISTED} d", "b"); b.set_xlabel("Phase")
    edge = np.arange(-6, 6.01, .5); mid = (edge[1:] + edge[:-1]) / 2; n = len(mid); profiles = []
    for second in (False, True):
        h = hours(t, second); k = np.digitize(h, edge) - 1; ok = (k >= 0) & (k < n); count = np.bincount(k[ok], minlength=n)
        m = np.bincount(k[ok], 1 - y[ok], n) / count
        profiles.append((m, np.sqrt(np.maximum(np.bincount(k[ok], (1 - y[ok]) ** 2, n) / count - m ** 2, 0) / count)))
    gh = [hours(gt, second) for second in (False, True)]; near = [np.abs(h) < 4 for h in gh]
    model = np.concatenate([np.interp(gh[q][near[q]], mid, profiles[q][0]) for q in (0, 1)])
    drop = np.concatenate([1 - 10 ** (-.4 * (gm[near[q]] - base)) for q in (0, 1)])
    scale = float((model * drop).sum() / (model ** 2).sum()); mag = lambda x: base - 2.5 * np.log10(1 - x * scale)
    for q, ax in enumerate((c, d)):
        m, e = profiles[q]; s = np.abs(gh[q]) < 6; tag = "cd"[q]; style(ax)
        ax.fill_between(mid, mag(m - e), mag(m + e), color=orange, alpha=.25, lw=0); ax.plot(mid, mag(m), color=orange, lw=1.8, label="TESS, scaled")
        ax.plot(gh[q][s], gm[s], "o", ms=7.5, color=blue, mec="white", mew=1, label="Gaia DR3"); ax.set_xlim(-6, 6); ax.set_xlabel("Hours from mid-eclipse")
        ax.set_title(("(c) First eclipse, phase 0", f"(d) Second eclipse, phase {SECOND:.3f}")[q], loc="left", fontsize=10.5)
        rows.extend((tag, round(x, 3), round(float(mag(v)), 4), round(float(mag(v + w) - mag(v)), 4)) for x, v, w in zip(mid, m, e))
        rows.extend((tag + "-gaia", round(x, 3), round(v, 4), round(w, 4)) for x, v, w in zip(gh[q][s], gm[s], ge[s]))
    c.set_ylim(17.2, 16.62); c.set_ylabel("G (mag)"); d.tick_params(labelleft=False); d.legend(frameon=False, fontsize=9, loc="lower left")
    fig.subplots_adjust(left=.09, right=.985, top=.965, bottom=.06)
    fig.savefig(OUT / "figure.pdf", metadata={"CreationDate": None}); fig.savefig(OUT / "figure.png", dpi=130); plt.close(fig)
    (OUT / "figure_data.csv").write_text("panel,x,y,error\n" + "\n".join(",".join(map(str, r)) for r in rows) + "\n")
    return dict(measured=drop.round(3).tolist(), predicted=(model * scale).round(3).tolist())


def main():
    OUT.mkdir(exist_ok=True)
    (t, y), (gt, gm, ge) = tess(), gaia()
    out = dict(blind_periods=blind(), gaia_in_eclipse=figure(t, y, gt, gm, ge), chance=chance(t, y, gt, gm))
    (OUT / "checks.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

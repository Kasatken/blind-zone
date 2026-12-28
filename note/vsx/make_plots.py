"""Plots for the VSX revision of Gaia DR3 5288119487531311232 (TIC 382437252).

  cd blind-zone && ../venv-spirals/bin/python ../vsx/make_plots.py

Needs data/triple (TESS light curves, Gaia DR3 epoch photometry) and artifacts/triple/result.json.
"""
import csv, json, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, ".")
from blindspot import triple as T
from blindspot.config import CADENCE
from blindspot.prep import WINDOW, local_trend

OUT = Path(__file__).resolve().parent
INK, SOFT, GRID, BLUE, ORANGE = "#191919", "#666666", "#e6e6e6", "#257de0", "#f47230"
R = json.load(open("artifacts/triple/result.json"))
P, SECOND = 10.46921, R["second_phase"]
EPOCH_HJD = 2459883.0309                              # HJD(UTC) of a deeper minimum
EPOCH = 2883.0317                                     # the same moment as BTJD (TDB), the scale of the data
NAME = "Gaia DR3 5288119487531311232 = TIC 382437252"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 11,
                     "text.color": INK, "axes.labelcolor": INK, "xtick.color": SOFT, "ytick.color": SOFT, "axes.edgecolor": "#bbbbbb",
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .8})


def hours(t, which):
    """Time from the nearest predicted minimum, hours; which = 0 for Min I, 1 for Min II."""
    return ((t - EPOCH - which * SECOND * P + P / 2) % P - P / 2) * 24


def tess():
    """All sectors: (BTJD, relative flux of the blended aperture). The slow trend is found outside the eclipses only."""
    t, y = [], []
    for _, a, f in T.load():
        inside = np.minimum(np.abs(hours(a, 0)), np.abs(hours(a, 1))) < 5
        i = np.round((a - a[0]) / CADENCE).astype(int)
        x = np.full(i[-1] + 1, np.nan); x[i[~inside]] = f[~inside]
        trend = local_trend(x, WINDOW)
        good = np.isfinite(trend)
        trend = np.interp(np.arange(len(x)), np.flatnonzero(good), trend[good])[i]
        r = f / trend
        s = 1.4826 * np.median(np.abs(r[~inside] - 1))
        ok = np.where(inside, np.abs(r - 1) < 12 * s, np.abs(r - 1) < 5 * s)
        t.append(a[ok]); y.append(r[ok])
    t, y = np.concatenate(t), np.concatenate(y)
    return t, y / np.median(y)


def gaia():
    with open("data/triple/gaia/epoch_photometry.csv") as f:
        rows = [r for r in csv.DictReader(f) if r["g_transit_mag"] not in ("", "null", "NaN") and r["variability_flag_g_reject"] == "false"]
    m = np.array([float(r["g_transit_mag"]) for r in rows])
    return np.array([float(r["g_transit_time"]) for r in rows]) - 1802.5, m, 1.0857 / np.array([float(r["g_transit_flux_over_error"]) for r in rows])


def wrap(phase):
    """Repeat points so that phases run from -0.25 to 1.25; returns phases and source indices."""
    p = np.concatenate([phase - 1, phase, phase + 1]); i = np.tile(np.arange(len(phase)), 3)
    k = (p >= -.25) & (p <= 1.25)
    return p[k], i[k]


def phase_plot(path, period, epoch, title, minima):
    (t, y), (gt, gm, ge) = tess(), gaia()
    y = -2500 * np.log10(y)
    fig, (a, b) = plt.subplots(2, 1, figsize=(10, 7.4), sharex=True, gridspec_kw=dict(hspace=.2))
    for ax in (a, b):
        ax.grid(axis="y", color=GRID, lw=.8); ax.set_axisbelow(True); ax.tick_params(length=0)
        for m in minima:
            ax.axvline(m, color="#bbbbbb", lw=.9, ls=(0, (4, 3)), zorder=0)
    if SECOND in minima:
        a.annotate(f"Min II, phase {SECOND:.3f}", (SECOND, 17.1), (8, 0), textcoords="offset points", fontsize=10, color=SOFT)
    p, i = wrap(((gt - epoch) / period) % 1)
    a.errorbar(p, gm[i], ge[i], fmt="o", ms=5.5, color=BLUE, mec="white", mew=.6, elinewidth=1)
    a.set_ylim(17.13, 16.62); a.set_ylabel("Gaia G (mag)")
    a.set_title("Gaia DR3 epoch photometry of the star itself, 65 transits", loc="left", fontsize=11, color=INK)
    n = 400
    k = np.minimum((((t - epoch) / period) % 1 * n).astype(int), n - 1)
    c = np.bincount(k, minlength=n); mean = np.bincount(k, y, n) / c
    err = np.sqrt(np.maximum(np.bincount(k, y * y, n) / c - mean ** 2, 0) / c)
    p, i = wrap((np.arange(n) + .5) / n)
    b.errorbar(p, mean[i], err[i], fmt="o", ms=3.4, color=ORANGE, mec="none", elinewidth=.7)
    b.set_ylim(2.75, -.55); b.set_ylabel("TESS, change (mmag)"); b.set_xlabel("Phase"); b.set_xlim(-.25, 1.25)
    b.set_title("TESS, 43 sectors, means in 0.0025 of phase; blended with TIC 382437243 (T = 11.3, 37\" away), amplitude strongly diluted",
                loc="left", fontsize=11, color=INK)
    fig.suptitle(title, x=.075, ha="left", fontsize=13.5, fontweight="bold", y=.975)
    fig.subplots_adjust(left=.075, right=.985, top=.865, bottom=.075)
    fig.savefig(path, dpi=150); plt.close(fig)
    return mean.max(), len(t), np.median(err)


def source_plot(path):
    """Where the light goes missing: TESS difference-image positions, sector by sector."""
    ra0, dec0 = T.NEIGHBOUR[1:3]
    xy = lambda ra, dec: ((ra - ra0) * np.cos(np.radians(dec0)) * 3600, (dec - dec0) * 3600)
    fig, ax = plt.subplots(figsize=(7.4, 6.6))
    ax.grid(color=GRID, lw=.8); ax.set_axisbelow(True); ax.tick_params(length=0); ax.axhline(0, color="#dddddd", lw=.8, zorder=0)
    stars = (("TIC 382437243, T = 11.3", *T.TARGET[1:3], 260, (0, -19), "center"),
             ("Gaia DR3 5288119491828412416, G = 16.0", 117.165002, -63.445953, 60, (0, 10), "center"),
             ("Gaia DR3 5288119491828412544, G = 18.4", 117.172231, -63.447228, 22, (0, -16), "center"))
    for name, ra, dec, size, off, ha in stars:
        x, y = xy(ra, dec); ax.scatter(x, y, s=size, color="#9a9a9a", zorder=2)
        ax.annotate(name, (x, y), off, textcoords="offset points", ha=ha, fontsize=9.5, color=SOFT)
    ax.scatter(0, 0, s=54, color=BLUE, zorder=3); ax.annotate("This star, G = 16.7", (2.4, -1), ha="right", va="center", fontsize=10.5, color=INK)
    for s in R["source"]:
        x, y = xy(s["ra"], s["dec"])
        ax.add_patch(plt.Circle((x, y), s["error_arcsec"], fill=False, ec=ORANGE, lw=1.4, zorder=4)); ax.plot(x, y, "+", color=ORANGE, ms=8, mew=1.6, zorder=5)
    ax.annotate("Fading source, TESS sectors\n1-4 and 13 (1-sigma circles)", (-5, .1), (-14, 7), textcoords="data", ha="center", fontsize=10, color=INK,
                arrowprops=dict(arrowstyle="-", color="#999999", lw=.8, shrinkB=0))
    ax.set_xlim(37, -27); ax.set_ylim(-34, 30); ax.set_aspect("equal")
    ax.set_xlabel("East of the star (arcsec); east is left"); ax.set_ylabel("North of the star (arcsec)")
    ax.set_title("Position of the eclipse source in TESS difference images", loc="left", fontsize=13, fontweight="bold", pad=12)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def eclipse_plot(path):
    """Gaia points over the TESS eclipse profiles; one common scale undoes the dilution."""
    (t, y), (gt, gm, _) = tess(), gaia()
    base = np.median(gm); edge = np.arange(-6, 6.01, .5); mid = (edge[1:] + edge[:-1]) / 2
    prof = []
    for q in (0, 1):
        h = hours(t, q); k = np.digitize(h, edge) - 1; ok = (k >= 0) & (k < len(mid))
        n = np.bincount(k[ok], minlength=len(mid)); d = np.bincount(k[ok], 1 - y[ok], len(mid)) / n
        e = np.sqrt(np.maximum(np.bincount(k[ok], (1 - y[ok]) ** 2, len(mid)) / n - d ** 2, 0) / n)
        prof.append((d, e))
    gh = [hours(gt, q) for q in (0, 1)]
    model = np.concatenate([np.interp(h[np.abs(h) < 4], mid, prof[q][0]) for q, h in enumerate(gh)])
    drop = np.concatenate([1 - 10 ** (-.4 * (gm[np.abs(h) < 4] - base)) for h in gh])
    scale = float((model * drop).sum() / (model ** 2).sum())
    mag = lambda d: base - 2.5 * np.log10(1 - np.clip(d * scale, -.5, .9))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.9), sharey=True, gridspec_kw=dict(wspace=.06))
    for q, ax in enumerate(axes):
        d, e = prof[q]
        ax.grid(axis="y", color=GRID, lw=.8); ax.set_axisbelow(True); ax.tick_params(length=0)
        ax.fill_between(mid, mag(d - e), mag(d + e), color=ORANGE, alpha=.25, lw=0); ax.plot(mid, mag(d), color=ORANGE, lw=2)
        near = np.abs(gh[q]) < 6; ax.plot(gh[q][near], gm[near], "o", ms=9, color=BLUE, mec="white", mew=1.2)
        ax.set_xlim(-6, 6); ax.set_xlabel("Hours from mid-eclipse")
        ax.set_title(("Min I, phase 0", f"Min II, phase {SECOND:.3f}")[q], loc="left", fontsize=11.5)
    axes[0].set_ylim(17.2, 16.62); axes[0].set_ylabel("Gaia G (mag)")
    axes[1].plot([], [], "o", ms=9, color=BLUE, mec="white", label="Gaia DR3 transits, 2014-2016"); axes[1].plot([], [], color=ORANGE, lw=2, label="TESS mean profile, 2018-2026, scaled")
    fig.legend(*axes[1].get_legend_handles_labels(), frameon=False, fontsize=9.5, loc="upper right", bbox_to_anchor=(.99, 1), ncols=1)
    fig.suptitle("Gaia measurements of the star follow the TESS eclipses", x=.075, ha="left", fontsize=13.5, fontweight="bold", y=.97)
    fig.subplots_adjust(left=.075, right=.985, top=.83, bottom=.12); fig.savefig(path, dpi=150); plt.close(fig)
    return dict(scale=scale, mid_mag=[float(mag(p[0]).max()) for p in prof], gaia=drop.round(3).tolist(), tess=(model * scale).round(3).tolist())


if __name__ == "__main__":
    print(phase_plot(OUT / "1_phase_plot.png", P, EPOCH, f"{NAME}\nP = {P} d, Min = HJD {EPOCH_HJD}", (0, 1, SECOND)))
    print(phase_plot(OUT / "2_old_period.png", T.LISTED, T.LISTED_EPOCH, f"{NAME}\nSame data folded with the period now in VSX, P = {T.LISTED} d", (0, 1)))
    print(eclipse_plot(OUT / "3_eclipses.png"))
    source_plot(OUT / "4_source_position.png")

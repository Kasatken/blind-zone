"""Figures for blindspot.triple (matplotlib is a dev dependency)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

FIRST, SECOND = "#257de0", "#f47230"                    # one colour per eclipse type
STAR, NEAR = "#6a4ce2", "#00b894"                       # and another pair for the two stars
INK, SOFT, GRID = "#191919", "#666666", "#e3e3e3"
KINDS = ((FIRST, "o", "первые затмения"), (SECOND, "s", "вторые затмения"))
plt.rcParams.update({"font.size": 11, "axes.edgecolor": GRID, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 12, "axes.titlecolor": INK,
                     "axes.titlelocation": "left", "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True, "legend.frameon": False})
comma = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",").replace("-", "−"))


def tidy(*axes):
    for a in axes:
        a.xaxis.set_major_formatter(comma); a.yaxis.set_major_formatter(comma)


def bins(x, y, edges):
    i = np.digitize(x, edges) - 1
    out = [(np.median(x[i == k]), np.median(y[i == k]), 1.25 * y[i == k].std() / (i == k).sum() ** .5) for k in range(len(edges) - 1) if (i == k).sum() > 4]
    return np.array(out).T


def folded(out, curves, period, epochs, shapes, fold, windows, shape):
    from .triple import local_trend_of
    fig = plt.figure(figsize=(11, 8)); g = fig.add_gridspec(2, 2, height_ratios=(1, 1.15), hspace=.38, wspace=.12)
    a = fig.add_subplot(g[0, :])
    ph = np.concatenate([((t - epochs[0]) / period + .25) % 1 - .25 for _, t, _ in curves])
    y = np.concatenate([f / local_trend_of(t, f) - 1 for _, t, f in curves]) * 100
    m = np.isfinite(y)
    x, v, e = bins(ph[m], y[m], np.linspace(-.25, .75, 241))
    a.axhline(0, color=GRID, lw=1); a.plot(x, v, "o", ms=4, color=SOFT)
    second = ((epochs[1] - epochs[0]) / period) % 1
    for c, p, s in ((FIRST, 0, "первые"), (SECOND, second, "вторые")):
        a.plot(x[np.abs(x - p) < .012], v[np.abs(x - p) < .012], "o", ms=5, color=c)
        a.annotate(f"{s}, фаза {p:.3f}".replace(".", ","), (p - .015, v.min() * .85), color=INK, ha="right")
    a.set(title=f"43 сектора TESS, сложенные с периодом {period:.4f} сут".replace(".", ","), xlabel="Фаза", ylabel="Яркость, % от средней", xlim=(-.25, .75))
    axes = [a]
    for k in (0, 1):
        b = fig.add_subplot(g[1, k], sharey=axes[1] if k else None); axes.append(b)
        u, r = fold(windows(curves, period, epochs[k])); o = np.abs(u) < .42
        b.plot(u[o] * 24, r[o] * 100, ".", ms=2, color="#c9c9c9", rasterized=True)
        x, v, e = bins(u[o], r[o] * 100, np.arange(-.42, .421, 1 / 48))
        grid = np.linspace(-.42, .42, 400); S = shape(np.r_[grid], *shapes[k]); A = np.c_[np.ones(len(x)), shape(x, *shapes[k])]
        q = np.linalg.lstsq(A, v, rcond=None)[0]
        b.plot(grid * 24, q[0] + q[1] * S, color=INK, lw=1.5)
        b.errorbar(x * 24, v, e, fmt=KINDS[k][1], ms=6, color=KINDS[k][0], mec="white", mew=1, elinewidth=1.2)
        b.set(title=f"{('Первые', 'Вторые')[k]} затмения: в среднем {-q[1]:.2f}%".replace(".", ","), xlabel="Часы от середины затмения", ylim=(-.62, .32))
        if k: b.tick_params(labelleft=False)
        else: b.set_ylabel("Яркость, % от средней")
    tidy(*axes); fig.savefig(out / "folded.png", dpi=150, bbox_inches="tight"); plt.close(fig)


def timing(out, rows, resid, trial, power, threshold, outer):
    fig, (a, b, c) = plt.subplots(3, 1, figsize=(11, 11.5), gridspec_kw=dict(hspace=.42))
    r, e = resid * 1440, rows[:, 4] * 1440
    for k, (col, mark, name) in enumerate(KINDS):
        m = rows[:, 0] == k
        a.errorbar(rows[m, 3], r[m], e[m], fmt=mark, ms=6, color=col, mec="white", mew=.8, elinewidth=.9, label=name)
        ph = rows[m, 3] / outer % 1
        b.errorbar(ph, r[m], e[m], fmt=mark, ms=5, color=col, mec="white", mew=.8, elinewidth=.7, alpha=.45)
    ph = rows[:, 3] / outer % 1
    for q in range(10):
        m = (ph * 10).astype(int) == q; w = 1 / e[m] ** 2
        b.errorbar((q + .5) / 10, (r[m] * w).sum() / w.sum(), w.sum() ** -.5, fmt="D", ms=8, color=INK, mec="white", elinewidth=2, label="среднее по группе" if q == 0 else None)
    for x in (a, b): x.axhline(0, color=SOFT, lw=1)
    a.set(title="O−C: отклонение каждого затмения от строго постоянного периода", xlabel="Время, BJD − 2 457 000, сут", ylabel="O−C, минуты"); a.legend(ncols=2, loc="upper left")
    b.set(title=f"Те же отклонения, сложенные с периодом {outer:.1f} сут из Gaia: волны нет".replace(".", ","), xlabel="Фаза 126,6-суточной орбиты", ylabel="O−C, минуты", xlim=(0, 1)); b.legend(loc="upper left")
    lim = np.percentile(np.abs(r) + e, 98) * 1.25
    a.set_ylim(-lim, lim); b.set_ylim(-lim, lim)
    c.plot(trial, power, color=FIRST, lw=1.5); c.axhline(threshold, color=SOFT, lw=1, ls="--")
    c.text(1450, threshold * 1.03, "99% случайных пиков ниже этой линии", ha="right", va="bottom", color=SOFT)
    c.axvline(outer, color=SECOND, lw=2); c.text(outer * 1.02, threshold * 1.22, "126,6 сут (Gaia)", color=INK)
    c.set(xscale="log", xlabel="Пробный период волны в O−C, сут", ylabel="Улучшение χ²", title="Есть ли в O−C хоть какой-то период", xlim=(22, 1500), ylim=(0, max(power.max(), threshold) * 1.35))
    tidy(a, b, c); c.set_xticks([25, 50, 100, 200, 400, 800]); c.minorticks_off()
    fig.savefig(out / "oc.png", dpi=150, bbox_inches="tight"); plt.close(fig)


def pixels(out, where, period, epochs):
    pick = [s for s in where if s["sector"] in (1, 2, 13)]
    fig, axes = plt.subplots(3, 3, figsize=(11, 10.5), gridspec_kw=dict(hspace=.22, wspace=.25, height_ratios=(1, 1, .8)))
    for j, s in enumerate(pick):
        mean, snr, ap, star, near, spot = s["_maps"]
        for a, im, name in ((axes[0, j], np.log10(np.clip(mean, 10, None)), "обычный снимок"), (axes[1, j], snr, "что гаснет в затмении")):
            a.imshow(im, origin="lower", cmap="Greys_r" if a is axes[0, j] else "Greys"); a.grid(False); a.set_xticks([]); a.set_yticks([])
            for y, x in zip(*np.nonzero(ap)):                              # outline of the pipeline aperture
                for (dy, dx), (xs, ys) in {(0, 1): ((.5, .5), (-.5, .5)), (0, -1): ((-.5, -.5), (-.5, .5)), (1, 0): ((-.5, .5), (.5, .5)), (-1, 0): ((-.5, .5), (-.5, -.5))}.items():
                    if not (0 <= y + dy < ap.shape[0] and 0 <= x + dx < ap.shape[1] and ap[y + dy, x + dx]):
                        a.plot([x + q for q in xs], [y + q for q in ys], color="#f47230", lw=1.8)
            a.plot(*star, "o", ms=11, mfc="none", mec=STAR, mew=2.6, label="TIC 382437243"); a.plot(*near, "s", ms=11, mfc="none", mec=NEAR, mew=2.6, label="сосед TIC 382437252")
            a.set_title(f"Сектор {s['sector']}: {name}", fontsize=11)
        t, F, _ = s["_pixels"]; F = F.reshape(len(F), *ap.shape); a = axes[2, j]
        for (x, y), col, mark in ((star, STAR, "o"), (near, NEAR, "s")):
            f = F[:, int(round(y)), int(round(x))]; U, Y = [], []
            for ep in epochs:
                for n in range(-20, 60):
                    u = t - ep - n * period; w = np.abs(u) < .5; o = w & (np.abs(u) > .14)
                    if (o & (u < 0)).sum() < 8 or (o & (u > 0)).sum() < 8 or (np.abs(u) < .05).sum() < 4: continue
                    U.append(u[w]); Y.append(f[w] / np.polyval(np.polyfit(u[o], f[o], 1), u[w]) - 1)
            x_, v, e = bins(np.concatenate(U), np.concatenate(Y) * 100, np.arange(-.4, .401, 1 / 24))
            a.errorbar(x_ * 24, v, e, fmt=mark, ms=5, color=col, mec="white", mew=.6, elinewidth=1)
        a.set_title("Яркость двух пикселей", fontsize=11); a.set_xlabel("Часы от середины затмения"); tidy(a)
    axes[2, 0].set_ylabel("Изменение яркости, %"); h, l = axes[0, 0].get_legend_handles_labels()
    h.append(plt.Line2D([], [], color="#f47230", lw=1.8)); l.append("апертура конвейера")
    fig.legend(h, l, loc="upper center", ncols=3, bbox_to_anchor=(.5, .95)); fig.savefig(out / "source.png", dpi=150, bbox_inches="tight"); plt.close(fig)


def prediction(out, gaia, period, listed):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True, gridspec_kw=dict(wspace=.08))
    drop = (10 ** (-.4 * np.array(gaia["dimming"])) - 1) * 100
    for a, key, p, name in zip(axes, ("ours", "listed"), (period, listed), ("Наш период", "Период из каталогов Gaia и VSX")):
        h = np.array(gaia[key]); dim = np.array(gaia["dimming"]) > .03; w = np.abs(h) < 14
        a.axvspan(-3.2, 3.2, color="#efefef", lw=0); a.axhline(0, color=SOFT, lw=1)
        a.plot(h[w & ~dim], drop[w & ~dim], "o", ms=7, color=SOFT, mec="white", label="обычная яркость"); a.plot(h[w & dim], drop[w & dim], "s", ms=9, color=NEAR, mec="white", label="сосед потускнел")
        a.set(title=f"{name}: {p:.4f} сут".replace(".", ","), xlabel="Часы от предсказанной середины затмения", xlim=(-14, 14), ylim=(-36, 7)); tidy(a)
    axes[0].set_ylabel("Яркость соседа по Gaia, %"); axes[1].legend(loc="lower right"); axes[0].text(0, 3.2, "затмение", ha="center", color=SOFT)
    fig.savefig(out / "gaia.png", dpi=150, bbox_inches="tight"); plt.close(fig)


def draw(out, curves, period, epochs, shapes, rows, resid, trial, power, threshold, outer, where, fold, windows, shape, gaia=None):
    folded(out, curves, period, epochs, shapes, fold, windows, shape)
    timing(out, rows, resid, trial, power, threshold, outer)
    pixels(out, where, period, epochs)
    if gaia:
        from .triple import LISTED
        prediction(out, gaia, period, LISTED)

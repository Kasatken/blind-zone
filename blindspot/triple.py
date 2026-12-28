"""Is TIC 382437243 an eclipsing binary with a third star? Eclipse times, O-C and the true source.

  python -m blindspot.triple          # needs FITS files in data/triple/raw, writes artifacts/triple/

Light curves: TESS-SPOC (sectors 1-13, 27-39) and QLP (61-98); target pixels: TESS-SPOC.
Optional: data/triple/gaia/epoch_photometry.csv, Gaia DR3 epoch photometry of the neighbour.
"""
import csv, json, re

import numpy as np
from astropy.io import fits
from scipy.optimize import least_squares

from . import pixels
from .config import ARTIFACTS, CADENCE, DATA

RAW, OUT = DATA / "triple" / "raw", ARTIFACTS / "triple"
PERIOD, EPOCH = 10.46914, (1417.3385, 1412.9975)       # start values: SPOC search of sectors 1-13
OUTER = 126.5994                                       # Gaia DR3 orbit of the bright star, days
HALF, SPAN = 0.14, 0.60                                # half-width of an eclipse and of a fitted window, days
TARGET = ("TIC 382437243", 117.180721, -63.458733, 11.291)
NEIGHBOUR = ("TIC 382437252", 117.164485, -63.451500, 16.267)
LISTED = 3.28785                                       # period of the neighbour in Gaia DR3 and VSX, days
LISTED_EPOCH = 1984.20909 + 0.409308 * LISTED - 1802.5  # its eclipse in Gaia DR3 (days from BJD 2455197.5), as BTJD


def light_curve(path):
    """30-minute means of the aperture flux: (time, flux relative to the sector median)."""
    with fits.open(path, memmap=False) as h:
        d = h[1].data
        name = "PDCSAP_FLUX" if "PDCSAP_FLUX" in d.names else "SAP_FLUX"
        t, f, q = (np.asarray(d[c], float) for c in ("TIME", name, "QUALITY"))
    ok = np.isfinite(t) & np.isfinite(f) & (q == 0)
    t, f = t[ok], f[ok] / np.median(f[ok])
    i = ((t - t[0]) / CADENCE).astype(int)
    n = np.bincount(i)
    keep = n >= 0.5 * np.median(n[n > 0])
    return np.bincount(i, t)[keep] / n[keep], np.bincount(i, f)[keep] / n[keep]


def load():
    out = []
    for p in sorted(RAW.glob("*lc.fits")):
        out.append((int(re.search(r"(?:-|ffi_)s(\d{4})", p.name).group(1)), *light_curve(p)))
    return sorted(out, key=lambda r: r[0])


def shape(u, width, flat):
    """Unit-depth eclipse: flat-bottomed bell (Mikulasek 2015)."""
    return 1 - (1 - np.exp(1 - np.cosh(np.clip(u / width, -30, 30)))) ** flat


def windows(curves, period, epoch, phase=0.0):
    """(cycle, sector, time from the predicted eclipse, flux) with enough points on both sides."""
    for sector, t, f in curves:
        for n in range(int(np.ceil((t[0] - epoch) / period - phase)), int((t[-1] - epoch) / period - phase) + 1):
            u = t - epoch - (n + phase) * period
            m = np.abs(u) < SPAN
            a, b = (u[m] < -HALF).sum(), (u[m] > HALF).sum()
            if a >= 10 and b >= 10 and (np.abs(u[m]) < HALF).sum() >= 9:
                yield n, sector, u[m], f[m]


def base(u):
    return np.c_[np.ones_like(u), u, u * u]


def fold(items):
    """Every window divided by a parabola through its out-of-eclipse points."""
    U, Y = [], []
    for _, _, u, f in items:
        o = np.abs(u) > HALF
        U.append(u); Y.append(f / (base(u) @ np.linalg.lstsq(base(u[o]), f[o], rcond=None)[0]) - 1)
    return np.concatenate(U), np.concatenate(Y)


def fit_shape(u, y):
    r = least_squares(lambda p: y + p[0] * shape(u - p[3], p[1], p[2]), (2e-3, 0.05, 1.0, 0.0),
                      loss="soft_l1", f_scale=8e-4, bounds=([0, .01, .3, -.1], [.1, .2, 6, .1]))
    return r.x


def time_event(u, f, width, flat, shifts=np.arange(-0.15, 0.1501, 0.002)):
    """Mid-eclipse offset, its error, depth and depth error; the eclipse sits on a free parabola."""
    B, best = base(u), []
    for s in shifts:
        A = np.c_[B, -shape(u - s, width, flat)]
        c, *_ = np.linalg.lstsq(A, f, rcond=None)
        best.append((((f - A @ c) ** 2).sum(), c[3]))
    chi, depth = np.array(best).T
    chi = np.where(depth > 0, chi, np.inf)
    k = int(np.argmin(chi))
    if not 3 <= k < len(shifts) - 3:
        return None
    var = chi[k] / (len(u) - 5)
    lo, hi = max(0, k - 12), k + 13                    # parabola near the minimum gives the error
    m = np.isfinite(chi[lo:hi])
    a, b, _ = np.polyfit(shifts[lo:hi][m], chi[lo:hi][m] / var, 2)
    if a <= 0:
        return None
    A = np.c_[B, -shape(u - shifts[k], width, flat)]
    return -b / (2 * a), a ** -0.5, depth[k], np.sqrt(var * np.linalg.inv(A.T @ A)[3, 3])


def timings(curves, period, epochs, shapes):
    rows = []
    for k in (0, 1):
        for n, sector, u, f in windows(curves, period, epochs[k]):
            r = time_event(u, f, *shapes[k])
            if r and r[2] > 4 * r[3] and r[1] < 0.03:
                rows.append((k, n, sector, epochs[k] + n * period + r[0], r[1], r[2], r[3]))
    return np.array(rows)


def linear(rows, extra=None, common=True):
    """Weighted ephemeris: one epoch per eclipse type, common or separate period, optional extra columns."""
    k, n, t, e = rows[:, 0], rows[:, 1], rows[:, 3], rows[:, 4]
    A = [k == 0, k == 1] + ([n] if common else [n * (k == 0), n * (k == 1)])
    A = np.array([np.asarray(c, float) for c in A] + ([] if extra is None else list(extra))).T
    c, *_ = np.linalg.lstsq(A / e[:, None], t / e, rcond=None)
    r = t - A @ c
    return c, np.sqrt(np.diag(np.linalg.inv((A / e[:, None]).T @ (A / e[:, None])))), r, float(((r / e) ** 2).sum())


def wave(rows, period):
    w = 2 * np.pi * rows[:, 3] / period
    return np.sin(w), np.cos(w)


def folded_signal(curves, trial, mask=None, width=0.2):
    """Deepest dip in the curves folded with `trial`: (depth ppm, significance). `mask`: (period, epochs) to cut out."""
    T, Y = [], []
    for _, t, f in curves:
        y = f / local_trend_of(t, f) - 1
        ok = np.isfinite(y) & (np.abs(y) < 5 * 1.4826 * np.nanmedian(np.abs(y)))
        for e in mask[1] if mask else ():
            ok &= np.abs((t - e + mask[0] / 2) % mask[0] - mask[0] / 2) > HALF
        T.append(t[ok]); Y.append(y[ok])
    t, y = np.concatenate(T), np.concatenate(Y)
    y, noise, best = y - np.median(y), y.std(), (0.0, 0.0)
    for start in np.arange(0, trial, width / 4):
        i = (t - start) % trial < width
        if i.sum() > 50:
            z = -y[i].mean() / (noise / i.sum() ** .5)
            best = max(best, (float(z), float(-y[i].mean() * 1e6)))
    return best[1], best[0]


def local_trend_of(t, f):
    from .prep import WINDOW, local_trend
    i = np.round((t - t[0]) / CADENCE).astype(int)
    x = np.full(i[-1] + 1, np.nan); x[i] = f
    return local_trend(x, WINDOW)[i]


def gaia_check(path, period, epochs):
    """Gaia watched the neighbour years before TESS: do its faint moments fall into the predicted eclipses?"""
    with open(path) as f:
        g = np.array([(float(r["g_transit_time"]) - 1802.5, float(r["g_transit_mag"])) for r in csv.DictReader(f)
                      if r["g_transit_mag"] not in ("", "null", "NaN") and r["variability_flag_g_reject"] == "false"])
    dm = g[:, 1] - np.median(g[:, 1])
    hours = lambda e, p: ((g[:, 0] - e + p / 2) % p - p / 2) * 24
    near = np.array([hours(e, period) for e in epochs])
    ours = near[np.abs(near).argmin(0), np.arange(len(g))]
    return dict(points=len(g), scatter=float(1.4826 * np.median(np.abs(dm))), time=g[:, 0].tolist(), dimming=dm.tolist(),
                ours=ours.tolist(), listed=hours(LISTED_EPOCH, LISTED).tolist())


def source(period, epochs):
    """Out-of-eclipse minus in-eclipse pixels: where on the sky does the missing light belong?"""
    out = []
    for p in sorted(RAW.glob("*tp.fits")):
        s = pixels.read(p)
        t, F, aperture, wcs = s["t"], s["flux"], s["aperture"], s["wcs"]
        times = [e + n * period for e in epochs for n in range(-20, 60)]
        diff, err, used = pixels.difference(t, F, times, 0.05, HALF, 0.5)
        mean = np.median(F, 0)
        (tx, ty), (nx, ny) = wcs.all_world2pix([TARGET[1:3], NEIGHBOUR[1:3]], 0)
        star = pixels.fit_star(mean, tx, ty)                       # the bright star sets the image width
        sig = abs(star[3])
        x, cov = pixels.fit_source(diff, err, sig)
        ex, ey = np.sqrt(np.diag(cov))[1:3]
        ra, dec = wcs.all_pix2world([x[1:3]], 0)[0]
        # both stars at their catalogue places: how much of the missing light belongs to each?
        c, ce = pixels.share(diff, err, sig, [(tx, ty), (nx, ny)])
        ratio = 10 ** (0.4 * (NEIGHBOUR[3] - TARGET[3]))
        out.append(dict(sector=s["sector"], eclipses=used, ra=float(ra), dec=float(dec), error_arcsec=float(np.hypot(ex, ey) * pixels.PIXEL),
                        to_target=pixels.separation((ra, dec), TARGET[1:3]), to_neighbour=pixels.separation((ra, dec), NEIGHBOUR[1:3]),
                        target_depth_ppm=float(c[0] / star[0] * 1e6), target_depth_err_ppm=float(ce[0] / star[0] * 1e6),
                        neighbour_depth=float(c[1] / star[0] * ratio), neighbour_depth_err=float(ce[1] / star[0] * ratio),
                        _maps=(mean, diff / err, aperture, (tx, ty), (nx, ny), x[1:3]), _pixels=(t, F.reshape(len(t), -1), aperture.shape)))
    return out


def main():
    rng = np.random.default_rng(20261227)
    OUT.mkdir(parents=True, exist_ok=True)
    curves, period, epochs = load(), PERIOD, list(EPOCH)
    print("sectors:", len(curves), "points:", sum(len(c[1]) for c in curves), f"span {curves[0][1][0]:.1f}..{curves[-1][1][-1]:.1f}")
    for _ in range(3):
        shapes = [fit_shape(*fold(windows(curves, period, epochs[k])))[1:3] for k in (0, 1)]
        rows = timings(curves, period, epochs, shapes)
        c, ce, resid, chi = linear(rows)
        good = np.abs(resid) < 4 * 1.4826 * np.median(np.abs(resid))
        c, ce, resid, chi = linear(rows[good])
        period, epochs = float(c[2]), [float(c[0]), float(c[1])]
    rows, dropped = rows[good], int((~good).sum())
    dof = len(rows) - 3
    grow = max(1.0, (chi / dof) ** 0.5)
    rows[:, 4] *= grow                                              # honest errors: chi2/dof = 1
    c, ce, resid, chi = linear(rows)
    sep, sepe, _, chi_sep = linear(rows, common=False)
    print(f"events {len(rows)} (dropped {dropped}), error scale {grow:.2f}, rms O-C {resid.std() * 1440:.1f} min, median error {np.median(rows[:, 4]) * 1440:.1f} min")
    print(f"P = {c[2]:.6f} +- {ce[2]:.6f}; T1 = {c[0]:.4f} +- {ce[0]:.4f}; T2 = {c[1]:.4f} +- {ce[1]:.4f}")
    phase = ((c[1] - c[0]) / c[2]) % 1
    print(f"second eclipse phase {phase:.4f} +- {np.hypot(ce[0], ce[1]) / c[2]:.4f} (from T1: {phase:.4f}); separate periods {sep[2]:.5f}+-{sepe[2]:.5f}, {sep[3]:.5f}+-{sepe[3]:.5f}, dchi2 {chi - chi_sep:.1f}")

    # half and double period
    def depth_at(k, ph, pick=lambda n: True):
        out = []
        for n, _, u, f in windows(curves, period, epochs[k], ph):
            if pick(n):
                A = np.c_[base(u), -shape(u, *shapes[k])]
                x, *_ = np.linalg.lstsq(A, f, rcond=None)
                v = ((f - A @ x) ** 2).sum() / (len(u) - 4)
                out.append((x[3], v * np.linalg.inv(A.T @ A)[3, 3]))
        out = np.array(out); w = 1 / out[:, 1]
        return float((out[:, 0] * w).sum() / w.sum() * 1e6), float(max(w.sum() ** -.5, out[:, 0].std() / len(out) ** .5) * 1e6), len(out)
    checks = dict(primary=depth_at(0, 0), secondary=depth_at(1, 0), half_period=depth_at(0, .5),
                  primary_even=depth_at(0, 0, lambda n: n % 2 == 0), primary_odd=depth_at(0, 0, lambda n: n % 2 == 1),
                  secondary_even=depth_at(1, 0, lambda n: n % 2 == 0), secondary_odd=depth_at(1, 0, lambda n: n % 2 == 1))
    for q, v in checks.items():
        print(f"  depth {q}: {v[0]:.0f} +- {v[1]:.0f} ppm ({v[2]} events)")

    listed = dict(found=folded_signal(curves, period), listed=folded_signal(curves, LISTED, (period, epochs)),
                  random=[folded_signal(curves, LISTED * q, (period, epochs))[1] for q in (.91, .94, .97, 1.03, 1.06, 1.09)])
    print("fold test (ppm, sigma):", {q: np.round(v, 1).tolist() for q, v in listed.items()})

    # O-C: is there a wave, and is it at the Gaia period?
    trial = 1 / np.linspace(1 / 1500, 1 / 22, 3000)
    def scan(r):
        return np.array([linear(r)[3] - linear(r, wave(r, p))[3] for p in trial])
    power = scan(rows)
    w, we, _, chi_w = linear(rows, wave(rows, OUTER))
    amp, amp_e = float(np.hypot(*w[3:])), float(np.mean(we[3:]))
    draws = np.hypot(rng.normal(w[3], we[3], 20000), rng.normal(w[4], we[4], 20000))
    peaks = []
    coarse = trial[::10]
    for _ in range(300):
        s = rows.copy(); s[:, 3] = rows[:, 3] - resid + rng.normal(0, rows[:, 4])
        base_chi = linear(s)[3]
        peaks.append(max(base_chi - linear(s, wave(s, p))[3] for p in coarse))
    best = float(trial[np.argmax(power)])
    fap = float(np.mean(np.array(peaks) >= power[::10].max()))
    print(f"wave at {OUTER} d: {amp * 1440:.2f} +- {amp_e * 1440:.2f} min, dchi2 {chi - chi_w:.1f} (2 dof), 99% upper limit {np.percentile(draws, 99) * 1440:.1f} min")
    print(f"strongest wave: {best:.1f} d, dchi2 {power.max():.1f}, chance of such a peak from noise {fap:.2f}")
    print(f"ratio {OUTER / period:.4f}")

    where = source(period, epochs)
    for s in where:
        print({q: round(v, 5) if isinstance(v, float) else v for q, v in s.items() if q[0] != "_"})
    x = np.array([[s["ra"], s["dec"]] for s in where]).mean(0)
    gaia, path = None, RAW.parent / "gaia" / "epoch_photometry.csv"
    if path.exists():
        gaia = gaia_check(path, period, epochs)
        for d, a, b in zip(gaia["dimming"], gaia["ours"], gaia["listed"]):
            if d > 0.03 or abs(a) < 4:
                print(f"Gaia: {d:+.3f} mag, {a:+.1f} h from our eclipse, {b:+.1f} h from the listed one")

    from .triple_plots import draw
    draw(OUT, curves, period, epochs, shapes, rows, resid, trial, power, np.percentile(peaks, 99), OUTER, where, fold, windows, shape, gaia)
    (OUT / "result.json").write_text(json.dumps(dict(
        period=[c[2], ce[2]], epochs_btjd=[[c[0], ce[0]], [c[1], ce[1]]], second_phase=phase, events=len(rows), dropped=dropped,
        rms_min=resid.std() * 1440, separate_periods=[[sep[2], sepe[2]], [sep[3], sepe[3]]], depths_ppm=checks, listed_period=dict(period=LISTED, **listed),
        outer=dict(period=OUTER, amplitude_min=amp * 1440, error_min=amp_e * 1440, dchi2=chi - chi_w, limit99_min=np.percentile(draws, 99) * 1440),
        strongest=dict(period=best, dchi2=float(power.max()), noise_chance=fap), mean_source=x.tolist(),
        source=[{q: v for q, v in s.items() if q[0] != "_"} for s in where], gaia=gaia,
        times=[dict(kind=int(r[0]) + 1, cycle=int(r[1]), sector=int(r[2]), btjd=round(r[3], 5), error=round(r[4], 5)) for r in rows]), indent=1))


if __name__ == "__main__":
    main()

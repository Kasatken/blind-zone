"""Second stage: which star fades? Difference images from TESS target pixels.

A dip in a light curve only says that something inside the aperture got fainter. A TESS pixel is 21 arcsec wide, so the
culprit may be a neighbour. Out-of-eclipse minus in-eclipse pixels leave an image of the missing light alone; its
position is fitted and compared with the star and with its Gaia DR3 neighbours.
"""
import re, warnings
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from scipy.optimize import least_squares

from .config import CADENCE

PIXEL = 21.0            # arcsec
WIDTH = 0.8             # Gaussian width of a star, pixels, when the star itself cannot be fitted
FLOOR = 2.5             # arcsec: positions are never trusted better than this (image shape is not really Gaussian)
SHAPE = 0.02            # a star's image differs from a Gaussian by about this share of its peak
MIN_SNR = 5.0           # weaker missing light has no usable position
FAR = 11.8              # chi2 of the offset, 2 degrees of freedom: 3 sigma
SATURATED = 6.8         # brighter stars bleed along columns, the missing light shows up at the ends of the trail
STAR, NEIGHBOUR, UNCLEAR = "star", "neighbour", "unclear"


def read(path):
    """Target pixel file -> good cadences only: time, flux cube, aperture, sky coordinates."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with fits.open(path, memmap=False) as h:
            t, F, q = (np.asarray(h[1].data[c], float) for c in ("TIME", "FLUX", "QUALITY"))
            head, aperture, wcs = h[0].header, (h[2].data & 2) > 0, WCS(h[2].header)
    ok = np.isfinite(t) & (q == 0) & np.isfinite(F).all((1, 2))
    sector = re.search(r"-s(\d{4})_", Path(path).name)
    return dict(t=t[ok], flux=F[ok], aperture=aperture, wcs=wcs, sector=int(sector.group(1)) if sector else head.get("SECTOR"))


def grid(shape):
    return np.mgrid[:shape[0], :shape[1]]


def psf(p, sig, xy):
    return p[0] * np.exp(-((xy[1] - p[1]) ** 2 + (xy[0] - p[2]) ** 2) / (2 * sig * sig))


def difference(t, flux, times, inside, near, far, need=(4, 8), weighted=False):
    """Mean image of the missing light over all events: (image, error, events used).

    `inside`: half-width counted as in eclipse; `near`..`far`: the stretch on both sides that sets the level, a straight
    line in every pixel. `need`: fewest cadences inside and on each side. `weighted`: better sampled events count more.
    """
    F = flux.reshape(len(t), -1)
    D, V, W = [], [], []
    for mid in times:
        u = t - mid
        i, o = np.abs(u) < inside, (np.abs(u) > near) & (np.abs(u) < far)
        if i.sum() < need[0] or (o & (u < 0)).sum() < need[1] or (o & (u > 0)).sum() < need[1]:
            continue
        A = np.c_[np.ones(o.sum()), u[o]]
        c, *_ = np.linalg.lstsq(A, F[o], rcond=None)
        s = 1.4826 * np.median(np.abs(F[o] - A @ c), 0)
        D.append((c[0] + np.outer(u[i], c[1]) - F[i]).mean(0)); V.append(s ** 2 * (1 / i.sum() + 1 / o.sum()))
        W.append(1 / (1 / i.sum() + 1 / o.sum()) if weighted else 1.0)
    if not D:
        return None, None, 0
    W = np.array(W)[:, None]
    shape = flux.shape[1:]
    return ((W * D).sum(0) / W.sum()).reshape(shape), (np.sqrt((W ** 2 * V).sum(0)) / W.sum()).reshape(shape), len(D)


def fit_star(mean, x, y):
    """The star in the ordinary image: (brightness, x, y, width, background)."""
    xy = grid(mean.shape)
    near = np.hypot(xy[1] - x, xy[0] - y) < 1.8
    return least_squares(lambda p: (psf(p, p[3], xy) + p[4] - mean)[near], (mean.max(), x, y, .8, 0)).x


def fit_source(diff, err, sig, starts=()):
    """Free position of the missing light: (parameters, covariance), errors scaled to the actual scatter."""
    xy = grid(diff.shape)
    j = np.unravel_index(np.argmax(diff / err), diff.shape)
    fits_ = [least_squares(lambda p: ((psf(p, sig, xy) + p[3] - diff) / err).ravel(), (diff.max(), x, y, 0))
             for x, y in [(j[1], j[0]), *starts]]
    res = min(fits_, key=lambda r: r.cost)
    scale = max(1, 2 * res.cost / (diff.size - 4))
    return res.x, scale * np.linalg.pinv(res.jac.T @ res.jac)


def share(diff, err, sig, places):
    """Stars kept at their catalogue places: how much of the missing light belongs to each? (amounts, errors)"""
    xy = grid(diff.shape)
    G = np.array([psf((1, x, y), sig, xy).ravel() for x, y in places] + [np.ones(diff.size)]).T / err.ravel()[:, None]
    c, *_ = np.linalg.lstsq(G, (diff / err).ravel(), rcond=None)
    chi = (((diff / err).ravel() - G @ c) ** 2).sum() / (diff.size - G.shape[1])
    return c[:-1], np.sqrt(np.diag(np.linalg.inv(G.T @ G)) * max(1, chi))[:-1]


def separation(a, b):
    """Arcsec between two nearby (ra, dec) in degrees."""
    return float(np.hypot((a[0] - b[0]) * np.cos(np.radians(a[1])), a[1] - b[1]) * 3600)


def event_times(t, period, epoch):
    """Every predicted event inside the observations; period 0 means a single event."""
    if not period > 0:
        return np.array([epoch])
    return epoch + period * np.arange(np.ceil((t[0] - epoch) / period), np.floor((t[-1] - epoch) / period) + 1)


def spans(duration, period=0.0):
    """(inside, near, far) in days for an eclipse of this duration seen with 30-minute exposures."""
    inside = max(duration / 2 - CADENCE / 2, 0.6 * CADENCE)
    near = duration / 2 + CADENCE
    far = near + np.clip(2 * duration, 0.25, 0.5)
    return inside, near, min(far, period - near) if period > 0 else far


def real_error(t, flux, times, window, err, used, period=0.0, need=(1, 4)):
    """Pixel errors including slow drifts: the same subtraction at moments when nothing happens."""
    inside, near, far = window
    quiet = np.ones(len(t), bool)
    for c in times:
        quiet &= np.abs(t - c) > near
    reach = min(period / 2, 4.0) if period > 0 else 4.0
    empty = []
    for shift in np.linspace(-reach, reach, 33):
        if abs(shift) < near + inside:
            continue
        d, _, n = difference(t[quiet], flux[quiet], np.asarray(times) + shift, inside, near, far, need, True)
        if n >= max(1, used / 2):
            empty.append(d * (n / used) ** .5)
    if len(empty) < 6:
        return err
    return np.maximum(err, np.sqrt(np.mean(np.square(empty), 0)))


def vet(stamp, times, duration, star, neighbours=(), period=0.0):
    """Does the star fade, or something next to it?

    `star`: dict(ra, dec, tmag); `neighbours`: the same plus `name`. Coordinates at the epoch of observation.
    The verdict is `neighbour` only when the star is excluded as the source. A star closer than a few arcsec cannot be
    told apart: such stars are listed in `also`.
    """
    t, F, wcs = stamp["t"], stamp["flux"], stamp["wcs"]
    out = dict(verdict=UNCLEAR, why="", events=0, snr=0.0, offset=None, offset_err=None, chi2=None, culprit=None, also=[])
    window = spans(duration, period)
    diff, err, used = difference(t, F, times, *window, need=(1, 4), weighted=True)
    out["events"] = used
    if used == 0:
        return out | dict(why="no usable event")
    if star["tmag"] < SATURATED:
        return out | dict(why="saturated")
    err = real_error(t, F, times, window, err, used, period)
    if not (err > 0).all():
        return out | dict(why="empty pixels")
    mean = np.median(F, 0)
    tx, ty = (float(v) for v in wcs.all_world2pix([[star["ra"], star["dec"]]], 0)[0])
    own = fit_star(mean, tx, ty)
    good = 0.5 < abs(own[3]) < 1.5 and np.hypot(own[1] - tx, own[2] - ty) < 1 and own[0] > 0
    sig = abs(own[3]) if good else WIDTH
    p, cov = fit_source(diff, np.hypot(err, SHAPE * diff.max()), sig, starts=[(tx, ty)])
    inside = -0.5 <= p[1] <= diff.shape[1] - 0.5 and -0.5 <= p[2] <= diff.shape[0] - 0.5
    snr = float(p[0] / cov[0, 0] ** .5) if inside and cov[0, 0] > 0 else 0.0
    out |= dict(snr=snr, _maps=(mean, diff / err, stamp["aperture"], (tx, ty), p[1:3]))
    if snr < MIN_SNR or not inside:
        return out | dict(why="too faint" if inside else "outside the image")
    C = np.linalg.inv(cov[1:3, 1:3] + np.eye(2) * (FLOOR / PIXEL) ** 2)
    miss = lambda x, y: float((p[1:3] - (x, y)) @ C @ (p[1:3] - (x, y)))
    place = wcs.all_pix2world([p[1:3]], 0)[0]
    out |= dict(ra=float(place[0]), dec=float(place[1]), offset=separation(place, (star["ra"], star["dec"])),
                offset_err=float(np.hypot(np.sqrt(np.trace(cov[1:3, 1:3]) / 2) * PIXEL, FLOOR)), chi2=miss(tx, ty))
    able = []
    for s in neighbours:                       # could this star lose that much light at all?
        x, y = wcs.all_world2pix([[s["ra"], s["dec"]]], 0)[0]
        depth = p[0] / own[0] * 10 ** (0.4 * (s["tmag"] - star["tmag"])) if own[0] > 0 else np.inf
        if miss(x, y) < FAR and depth < 1.3:
            able.append(dict(name=s["name"], tmag=round(float(s["tmag"]), 2), chi2=round(miss(x, y), 2), depth=round(float(depth), 4),
                             from_star=round(separation((s["ra"], s["dec"]), (star["ra"], star["dec"])), 1)))
    able.sort(key=lambda s: s["chi2"])
    if out["chi2"] > FAR:
        return out | dict(verdict=NEIGHBOUR, culprit=able[0] if able else None, also=able[1:])
    return out | dict(verdict=STAR, also=able)

"""Quadratic limb-darkened transit of a circular orbit, averaged over 30-minute exposures.

Written from scratch so the same few lines can run in Python and in the browser;
tests/test_transit.py checks it against the reference package `batman`.
"""
import numpy as np
from numba import njit

from .config import CADENCE

R_EARTH = 0.0091577     # in solar radii
NODES = 40
SUPERSAMPLE = 7


def stellar_mass(logg, rad):
    return 10 ** (logg - 4.438) * rad ** 2


def limb_darkening(teff):
    """Rough linear fit for the TESS band; good to ~0.05, which is below our noise."""
    return float(np.clip(0.25 + (5800 - teff) * 6e-5, 0.15, 0.45)), 0.28


def scaled_axis(period, mass, rad):
    return 4.2083 * period ** (2 / 3) * mass ** (1 / 3) / rad


def duration_days(period, rp, b, mass, rad):
    """First-to-fourth contact duration."""
    a = scaled_axis(period, mass, rad)
    k = rp * R_EARTH / rad
    s = np.sqrt(max((1 + k) ** 2 - b * b, 0.0)) / a / np.sqrt(max(1 - (b / a) ** 2, 1e-9))
    return period / np.pi * np.arcsin(min(s, 1.0))


@njit(cache=True)
def blocked(z, k, u1, u2):
    """Fraction of starlight blocked by a disc of radius k at distance z (stellar radii)."""
    if z >= 1 + k:
        return 0.0
    lo, hi = abs(z - k), min(1.0, z + k)
    total = 0.0
    if k > z:                                   # rings that are covered completely
        r2 = min(k - z, 1.0) ** 2
        c = 1 - (1 - r2) ** 1.5
        total += np.pi * ((1 - u1 - u2) * r2 + (u1 + 2 * u2) * 2 / 3 * c - u2 * (r2 - r2 * r2 / 2))
    mid, half = 0.5 * (hi + lo), 0.5 * (hi - lo)
    if half > 0 and z > 0:
        for i in range(NODES):                  # Chebyshev nodes tame the end-point square roots
            th = np.pi * (i + 0.5) / NODES
            r = mid + half * np.cos(th)
            mu = np.sqrt(max(1 - r * r, 0.0))
            inten = 1 - u1 * (1 - mu) - u2 * (1 - mu) ** 2
            c = (r * r + z * z - k * k) / (2 * r * z)
            total += inten * 2 * r * np.arccos(min(1.0, max(-1.0, c))) * np.sin(th) * np.pi / NODES * half
    return total / (np.pi * (1 - u1 / 3 - u2 / 6))


@njit(cache=True)
def transit_curve(n, t0, period, rp, b, mass, rad, u1, u2):
    """Relative flux on the grid. t0 and period are in days, t = i * CADENCE."""
    k = rp * R_EARTH / rad
    a = 4.2083 * period ** (2 / 3) * mass ** (1 / 3) / rad
    cosi = b / a
    out = np.ones(n)
    for i in range(n):
        s = 0.0
        for j in range(SUPERSAMPLE):
            t = i * CADENCE + ((j + 0.5) / SUPERSAMPLE - 0.5) * CADENCE
            ph = 2 * np.pi * (t - t0) / period
            if np.cos(ph) <= 0:
                continue
            z = a * np.sqrt(np.sin(ph) ** 2 + (cosi * np.cos(ph)) ** 2)
            s += blocked(z, k, u1, u2)
        out[i] = 1 - s / SUPERSAMPLE
    return out

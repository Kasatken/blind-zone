"""Put synthetic planets into real light curves, before detrending, and build network inputs."""
import numpy as np
from numba import njit, prange

from .config import CADENCE, N_CADENCES
from .prep import PROCESSED, detrend
from .transit import R_EARTH, duration_days, limb_darkening, stellar_mass, transit_curve

FOLDS = 3


class Stars:
    """Processed curves plus stellar parameters; `quiet` stars are dwarfs without known signals."""

    def __init__(self):
        z = np.load(PROCESSED)
        self.tic, self.sector, self.role = z["tic"], z["sector"], z["role"]
        self.flux, self.t0, self.tmag = z["flux"], z["t0"], z["tmag"]
        self.teff, self.logg, self.rad, self.crowd = z["teff"], z["logg"], z["rad"], z["crowd"]
        # many catalogue rows lack log g; on the main sequence mass follows radius closely, and
        # transit duration only depends on its cube root
        self.mass = np.where(np.isfinite(self.logg), stellar_mass(self.logg, self.rad), self.rad ** 1.1)
        small = (self.rad >= 0.3) & (self.rad <= np.where(np.isfinite(self.logg), 2.0, 1.6))
        dwarf = small & ~(self.logg < 3.9) & np.isfinite(self.teff)
        self.quiet = np.flatnonzero((self.role == "quiet") & dwarf)
        # fold depends on the star id only, so one star can never sit on both sides of a split
        self.fold = (self.tic * 2654435761 % 2**32) % FOLDS


# columns of a parameter table
P_T0, P_PER, P_RP, P_B, P_MASS, P_RAD, P_U1, P_U2, P_DUR = range(9)


def params_for(stars, i, t0, period, rp, b, jitter=0.0):
    u1, u2 = limb_darkening(stars.teff[i])
    m, r = float(stars.mass[i]), float(stars.rad[i])
    return np.array([t0, period, rp, b, m, r, u1 + jitter, u2, duration_days(period, rp, b, m, r)])


@njit(cache=True)
def transit_label(n, t0, period, dur):
    """1 where the middle of the exposure lies inside a transit."""
    out = np.zeros(n, np.float32)
    k = np.ceil((-dur - t0) / period)
    while t0 + k * period < n * CADENCE + dur:
        c = t0 + k * period
        a = max(0, int(np.ceil((c - dur / 2) / CADENCE - 0.25)))
        b = min(n - 1, int(np.floor((c + dur / 2) / CADENCE + 0.25)))
        for i in range(a, b + 1):
            out[i] = 1
        k += 1
    return out


@njit(cache=True)
def count_transits(flux, t0, period, dur):
    """Transits with at least half of their cadences present."""
    n, seen = len(flux), 0
    k = np.ceil(-t0 / period)
    while t0 + k * period < n * CADENCE:
        c = t0 + k * period
        a, b = int(np.round((c - dur / 2) / CADENCE)), int(np.round((c + dur / 2) / CADENCE))
        good = 0
        for i in range(max(a, 0), min(b, n - 1) + 1):
            if not np.isnan(flux[i]):
                good += 1
        if good >= 0.5 * (b - a + 1):
            seen += 1
        k += 1
    return seen


@njit(cache=True)
def squash(x):
    """Dips beyond 6 sigma are compressed, never cut: a deeper dip must always look deeper. The first networks saw
    everything below -12 as the same -12 and stopped gaining confidence with the size of the planet."""
    return min(x, 5.0) if x > -6 else -6 - 4 * np.log1p((-x - 6) / 4)


@njit(parallel=True, nogil=True, cache=True)
def make_batch(flux, params, flip, cut=False):
    """Inject (when period > 0), detrend. Returns network features, labels and residuals.

    `cut`: the old input, clipped at -12 sigma; only for comparison with the first networks.
    """
    m, n = flux.shape
    feats = np.zeros((m, 3, n), np.float32)
    label = np.zeros((m, n), np.float32)
    resid = np.empty((m, n))
    for i in prange(m):
        f = flux[i].astype(np.float64)
        if flip[i]:
            f = f[::-1].copy()
        p = params[i]
        if p[P_PER] > 0:
            f = f * transit_curve(n, p[P_T0], p[P_PER], p[P_RP], p[P_B], p[P_MASS], p[P_RAD], p[P_U1], p[P_U2])
            label[i] = transit_label(n, p[P_T0], p[P_PER], p[P_DUR])
        x, trend, sigma = detrend(f)
        resid[i] = x
        for j in range(n):
            if not np.isnan(x[j]):
                feats[i, 0, j] = (min(max(x[j], -12.0), 5.0) if cut else squash(x[j])) / 3
                feats[i, 1, j] = 1
                feats[i, 2, j] = np.arcsinh((trend[j] - 1) / sigma) / 3
            else:
                label[i, j] = 0
    return feats, label, resid


def draw_planet(rng, stars, i, sigma, pmin=0.5, pmax=60.0):
    """Training planets: mostly close to the detection limit, where there is something to learn."""
    for _ in range(100):
        period = np.exp(rng.uniform(np.log(pmin), np.log(pmax)))
        b, t0 = rng.uniform(0, 1.0), rng.uniform(0, period)
        if t0 > N_CADENCES * CADENCE:
            continue
        if rng.random() < 0.75:                      # aim at a chosen signal-to-noise ratio
            dur = duration_days(period, 2.0, min(b, 0.9), float(stars.mass[i]), float(stars.rad[i]))
            nt = max(1, int(24 / period))
            snr = np.exp(rng.uniform(np.log(5), np.log(30)))
            depth = snr * sigma / np.sqrt(max(dur / CADENCE, 1) * nt)
            rp = float(np.clip(np.sqrt(depth) * stars.rad[i] / R_EARTH, 0.6, 18))
        else:
            rp = np.exp(rng.uniform(np.log(0.8), np.log(16)))
        p = params_for(stars, i, t0, period, rp, b, rng.normal(0, 0.05))
        if p[P_DUR] > 0 and count_transits(stars.flux[i], t0, period, p[P_DUR]) >= 1:
            return p
    return np.zeros(9)


def draw_giant(rng, stars, i):
    """Big planets that cross the star once or twice while we look: rare among the others, and easy to distrust."""
    for _ in range(100):
        period = np.exp(rng.uniform(np.log(12), np.log(60)))
        rp, b, t0 = np.exp(rng.uniform(np.log(4.5), np.log(17))), rng.uniform(0, 1.0), rng.uniform(0, min(period, N_CADENCES * CADENCE))
        p = params_for(stars, i, t0, period, rp, b, rng.normal(0, 0.05))
        if p[P_DUR] > 0 and count_transits(stars.flux[i], t0, period, p[P_DUR]) >= 1:
            return p
    return np.zeros(9)

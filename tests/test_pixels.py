"""Synthetic TESS stamps with a known culprit: the star in the centre, or a faint star one pixel away."""
import numpy as np
from astropy.wcs import WCS
from scipy.special import erf

from blindspot.pixels import NEIGHBOUR, PIXEL, STAR, UNCLEAR, difference, event_times, vet

RA, DEC, PERIOD, EPOCH, DURATION = 120.0, -40.0, 3.3, 1001.2, 0.12


def sky():
    w = WCS(naxis=2)
    w.wcs.ctype, w.wcs.crval, w.wcs.crpix = ["RA---TAN", "DEC--TAN"], [RA, DEC], [6.0, 6.0]      # star in pixel (5, 5)
    w.wcs.cdelt = [-PIXEL / 3600, PIXEL / 3600]
    return w


def light(x, y, n=11, sig=0.75, wings=0.12):
    """A star as TESS sees it: integrated over pixels, with broad wings. Not the Gaussian that `vet` fits."""
    k = np.arange(n)
    def one(s):
        px, py = (0.5 * (erf((k + .5 - c) / (s * 2 ** .5)) - erf((k - .5 - c) / (s * 2 ** .5))) for c in (x, y))
        return np.outer(py, px)
    return (1 - wings) * one(sig) + wings * one(2.2 * sig)


def stamp(star_depth=0.0, near_depth=0.0, at=(6.0, 5.0), seed=1):
    """27 days of 30-minute images: a 10 mag star, a 13.5 mag star at pixel `at`, pointing drift, sky, noise."""
    rng, w = np.random.default_rng(seed), sky()
    t = 1000 + np.arange(0, 27, 1 / 48)
    t = t[(t < 1013) | (t > 1014.2)]                                                     # data downlink
    dip = np.abs((t - EPOCH + PERIOD / 2) % PERIOD - PERIOD / 2) < DURATION / 2
    big, small = 15000.0, 15000.0 * 10 ** (-0.4 * 3.5)
    drift = 0.01 * np.sin(2 * np.pi * (t - 1000) / 13.0)
    F = np.array([big * (1 - star_depth * d) * light(5 + q, 5 - q / 2) + small * (1 - near_depth * d) * light(at[0] + q, at[1] - q / 2)
                  for d, q in zip(dip, drift)])
    F += 3 * np.sin(t / 2)[:, None, None] + rng.normal(0, 1, F.shape) * np.sqrt(np.maximum(F, 0) / 1296 + 2.0)
    ra, dec = w.all_pix2world([at], 0)[0]
    star, near = dict(ra=RA, dec=DEC, tmag=10.0), dict(name="near", ra=ra, dec=dec, tmag=13.5)
    return dict(t=t, flux=F, aperture=np.ones((11, 11), bool), wcs=w, sector=1), star, near


def run(**k):
    s, star, near = stamp(**k)
    return vet(s, event_times(s["t"], PERIOD, EPOCH), DURATION, star, [near], PERIOD)


def test_dip_on_the_star():
    r = run(star_depth=0.003)
    assert r["verdict"] == STAR and r["offset"] < 4 and r["snr"] > 10
    assert not r["also"]                                     # the neighbour is excluded


def test_dip_in_the_next_pixel():
    r = run(near_depth=0.15)
    assert r["verdict"] == NEIGHBOUR and r["culprit"]["name"] == "near"
    assert abs(r["offset"] - PIXEL) < 5
    assert abs(r["culprit"]["depth"] - 0.15) < 0.05          # its own depth, not the diluted one


def test_no_dip_gives_no_verdict():
    r = run()
    assert r["verdict"] == UNCLEAR and r["culprit"] is None


def test_same_answer_for_other_noise():
    for seed in range(2, 12):
        assert run(star_depth=0.003, seed=seed)["verdict"] == STAR
        assert run(near_depth=0.15, seed=seed)["verdict"] == NEIGHBOUR


def test_difference_measures_missing_light():
    s, _, _ = stamp(star_depth=0.003)
    d, e, n = difference(s["t"], s["flux"], event_times(s["t"], PERIOD, EPOCH), 0.05, 0.09, 0.4)
    assert n >= 7 and abs(d.sum() / (0.003 * 15000) - 1) < 5 * np.sqrt((e ** 2).sum()) / 45

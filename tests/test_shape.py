"""Third stage: synthetic pairs of stars must obey simple physics, and portraits must show what tells them from planets."""
import numpy as np
import pytest

from blindspot.config import CADENCE, N_CADENCES
from blindspot.eclipse import eclipse_days, eclipses
from blindspot.shape import CLOSE, note, portrait
from blindspot.transit import R_EARTH, duration_days, scaled_axis, transit_curve

SUN = np.array([1.0, 5772.0, 4.438, 10.0])
P, E, D = 3.7, 1.9, 0.13


def noisy(f, seed=0, sigma=3e-4):
    rng = np.random.default_rng(seed)
    x = f * (1 + 0.003 * np.sin(np.arange(N_CADENCES) / 90)) + rng.normal(0, sigma, N_CADENCES); x[600:650] = np.nan
    return x.astype(np.float32)


def pair(k, b, glow, period=P, dilute=1.0, shift=0.0):
    f = eclipses(N_CADENCES, E, period, k, b, scaled_axis(period, 1 + k, 1.0), glow, 0.3, 0.28, shift, 0.0)
    return 1 + dilute * (f - 1)


def test_dark_small_companion_is_a_planet():
    rp = 11.0; a = scaled_axis(P, 1.0, 1.0)
    ours = eclipses(N_CADENCES, E, P, rp * R_EARTH, 0.3, a, 0.0, 0.3, 0.28, 0.0, 0.0)
    assert np.abs(ours - transit_curve(N_CADENCES, E, P, rp, 0.3, 1.0, 1.0, 0.3, 0.28)).max() < 1e-6


def test_equal_stars_lose_half_of_the_light_twice():
    f = pair(1.0, 0.0, 1.0, period=20.0)               # slow enough for half an hour to be short
    t = np.arange(N_CADENCES) * CADENCE
    for centre in (E, E + 10):
        assert abs(f[np.abs(t - centre) < 0.02].min() - 0.5) < 0.06


def test_second_eclipse_scales_with_brightness():
    t = np.arange(N_CADENCES) * CADENCE; at = np.abs(t - E - P / 2) < 0.02
    deep, faint = 1 - pair(0.3, 0.0, 0.8)[at].min(), 1 - pair(0.3, 0.0, 0.2)[at].min()
    assert 3 < deep / faint < 4.2                      # not exactly 4: the total light changes too


@pytest.mark.parametrize("seed", range(5))
def test_portrait_separates_the_two(seed):
    planet, _, p = portrait(noisy(transit_curve(N_CADENCES, E, P, 10.0, 0.2, 1.0, 1.0, 0.3, 0.28), seed), 0.0, P, E, duration_days(P, 10.0, 0.2, 1.0, 1.0), SUN)
    grazing, _, g = portrait(noisy(pair(0.8, 1.5, 0.5, dilute=0.4), seed), 0.0, P, E, eclipse_days(P, 0.8, 1.5, scaled_axis(P, 1.8, 1.0)), SUN)
    c = CLOSE // 2; edge = slice(c + 3, c + 5)         # just inside the edge of the dip: still deep for a planet, already recovering for a V
    assert planet[0, edge].mean() < grazing[0, edge].mean() - 0.1
    assert g[9] > 5 and p[9] < 4.5                     # square roots of 25 and 20 sigma: the second dip


def test_half_period_shows_up_as_odd_and_even():
    f = noisy(pair(0.9, 0.3, 0.85, period=2 * P, dilute=0.05))
    _, _, v = portrait(f, 0.0, P, E, D, SUN)
    _, _, w = portrait(noisy(transit_curve(N_CADENCES, E, P, 10.0, 0.2, 1.0, 1.0, 0.3, 0.28)), 0.0, P, E, D, SUN)
    assert v[8] > 2 > w[8]


def test_notes():
    assert note("retired as TFOP FP/NEB") == "neighbour" and note("v-shaped; likely EB") == "binary" and note("") == "other"

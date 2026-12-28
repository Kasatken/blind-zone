"""Eclipse timing on synthetic curves: a known wave must come back, a constant period must stay flat."""
import numpy as np

from blindspot.triple import linear, shape, timings, wave


def fake(amplitude, seed=1):
    rng, period, outer = np.random.default_rng(seed), 10.47, 126.6
    curves = []
    for s in range(30):
        t = np.arange(0, 26, 1 / 48) + 27.0 * s
        f = 1 + 0.003 * np.sin(2 * np.pi * t / 9) + rng.normal(0, 4e-4, len(t))
        for k, e in enumerate((3.0, 9.1)):
            for n in range(90):
                c = e + n * period
                f -= 0.002 * shape(t - c - amplitude * np.sin(2 * np.pi * c / outer), 0.05, 1.0)
        curves.append((s, t, f))
    rows = timings(curves, period, (3.0, 9.1), [(0.05, 1.0)] * 2)
    c, e, _, chi = linear(rows, wave(rows, outer))
    return np.hypot(*c[3:]), e[3:].mean(), chi / (len(rows) - 5)


def test_wave_recovered():
    a, e, chi = fake(0.02)
    assert abs(a - 0.02) < 4 * e and chi < 1.6


def test_constant_period_is_flat():
    a, e, chi = fake(0.0)
    assert a < 4 * e and 0.5 < chi < 1.6

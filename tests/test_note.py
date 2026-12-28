"""The blind search must find a hidden period, and the clock must put eclipses at zero hours."""
import numpy as np
import pytest

from blindspot import note
from blindspot.triple import shape


def test_blind_search_finds_a_hidden_period():
    rng, period, curves = np.random.default_rng(3), 7.31, []
    for s in range(6):
        t = np.arange(0, 26, 1 / 48) + 27.0 * s
        f = 1 + 0.003 * np.sin(2 * np.pi * t / 9) + rng.normal(0, 4e-4, len(t))
        for n in range(30):
            f -= 0.002 * shape(t - 2.0 - n * period, 0.05, 1.0)
        curves.append((s, t, f))
    assert note.search(curves) == pytest.approx(period, rel=2e-3)


def test_eclipses_are_at_zero_hours():
    cycles = note.EPOCH + np.arange(-300, 100, 37) * note.PERIOD
    assert np.allclose(note.hours(cycles), 0, atol=1e-6)
    assert np.allclose(note.hours(cycles + note.SECOND * note.PERIOD, True), 0, atol=1e-6)
    assert note.hours(np.array([note.EPOCH - 0.1]))[0] == pytest.approx(-2.4)

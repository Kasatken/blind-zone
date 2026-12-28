"""The distance model: blur, noise and grain must behave like a real, more distant picture."""
import numpy as np
import torch

from spirals.config import NOISE, R90, SIDE, STAR
from spirals.far import SIGMA, UNIT, grain_sigma, move, rows, star_sigma
from spirals.prep import grain

T = lambda *v: torch.tensor(v, dtype=torch.float64)


def spot(sigma):
    y = torch.arange(SIDE, dtype=torch.float64) - SIDE // 2
    g = torch.exp(-0.5 * (y / sigma) ** 2)
    return (g[:, None] * g[None])[None]


def width(p):
    """FWHM of a centred spot along a row."""
    r = p[0, SIDE // 2, SIDE // 2:].numpy(); r = r / r[0]; k = int(np.argmax(r < 0.5))
    return 2 * (k - 1 + (r[k - 1] - 0.5) / (r[k - 1] - r[k]))


def test_a_star_grows_as_distance_does():
    q0, k = 9.0, 3.0
    s = spot(float(star_sigma(T(q0))[0]))
    assert abs(width(s) - UNIT / q0) < 0.1
    assert abs(width(move(s, T(q0), T(q0 / k))) / (UNIT / q0 * k) - 1) < 0.03


def test_no_move_changes_nothing():
    x = torch.rand(2, SIDE, SIDE, dtype=torch.float64)
    assert torch.allclose(move(x, T(8, 5), T(8, 5)), x, atol=1e-6)


def test_noise_has_the_right_strength_and_grain():
    torch.manual_seed(1)
    flat = torch.full((60, SIDE, SIDE), 0.5, dtype=torch.float64)
    # a sky that already has the grain of a sharp picture, then moved away
    q0, q1 = torch.full((60,), 9.0, dtype=torch.float64), torch.full((60,), 3.0, dtype=torch.float64)
    G = rows(grain_sigma(q0)); G = G / (G ** 2).sum(2, keepdim=True) ** 0.5
    sky = flat + NOISE * (G @ torch.randn_like(flat) @ G.transpose(1, 2))
    for dim in (1.0, 3.0):
        y = move(sky, q0, q1, dim * torch.ones_like(q0))
        assert abs(y.std().item() / (dim * NOISE) - 1) < 0.06
        # the same grain measure that is used on real pictures (there on the full 424-pixel scale)
        big = [np.kron(p.numpy(), np.ones((1, 1))) for p in y[:12]]
        got = np.median([_half(p) for p in big])
        assert abs(got / (UNIT / 3.0 / STAR) - 1) < 0.15


def _half(p):
    c = p - p.mean(); a = np.fft.irfft2(np.abs(np.fft.rfft2(c)) ** 2); r = (a[0, :24] + a[:24, 0]) / 2 / a[0, 0]; k = int(np.argmax(r < 0.5))
    return k - 1 + (r[k - 1] - 0.5) / (r[k - 1] - r[k])


def test_grain_measure_follows_enlargement():
    rng, out = np.random.default_rng(0), []
    from scipy import ndimage as nd
    for s in (2.0, 4.0):
        n = int(np.ceil(424 / s)) + 2
        out.append(grain(nd.zoom(rng.normal(0, 3.5, (n, n)), s, order=1)[:424, :424]))
    assert abs(out[1] / out[0] - 2) < 0.15


def test_edges_do_not_darken():
    x = torch.ones(1, SIDE, SIDE, dtype=torch.float64)
    assert move(x, T(9), T(1.5)).min() > 0.999

"""The network's input must keep the depth of a dip."""
import numpy as np

from blindspot.config import N_CADENCES
from blindspot.pretrain import hide
from blindspot.synth import make_batch, squash


def test_deeper_always_looks_deeper():
    x = np.linspace(-300, 8, 4000); y = np.array([squash(v) for v in x])
    assert (np.diff(y[x < 5]) > 0).all() and np.allclose(y[np.abs(x) < 5], x[np.abs(x) < 5])
    assert -30 < y[0] < -20


def test_old_input_is_still_there():
    rng = np.random.default_rng(0); f = (1 + rng.normal(0, 3e-4, (1, N_CADENCES))).astype(np.float32); f[0, 500:512] -= 0.03
    none, no = np.zeros((1, 9)), np.zeros(1, bool)
    old, new = make_batch(f, none, no, True)[0][0, 0], make_batch(f, none, no)[0][0, 0]
    assert np.isclose(old.min(), -4) and new.min() < -4.5
    small = old > -1.9
    assert np.allclose(old[small], new[small])


def test_hidden_pieces_are_really_hidden():
    x = np.ones((3, 3, N_CADENCES), np.float32); x[:, 1, 100:200] = 0
    left, gone = hide(np.random.default_rng(0), x)
    assert (left[:, 0][gone] == 0).all() and (left[:, 1][gone] == 0).all() and not gone[:, 100:200].any()
    assert 0.1 < gone.mean() < 0.25


def test_a_lost_point_does_not_cut_a_dip():
    from blindspot.hunt import measure
    x = np.random.default_rng(0).normal(0, 1, 300); u = np.abs(np.arange(300) - 150)
    x -= 60 * np.clip(1 - u / 8, 0, 1)
    whole = measure(x, 1e-3, 150); y = x.copy(); y[149] = np.nan; holed = measure(y, 1e-3, 150)
    assert not whole[4] and not holed[4] and abs(whole[2] - holed[2]) < 0.6 and abs(whole[1] - holed[1]) < 0.004

"""The repaired count must be right on average, and its interval must keep its promise."""
import numpy as np

from spirals.measure import at_equal_false, repaired, threshold, trial, wilson
from spirals.train import auc


def fake(rng, n, hit, false, share=0.3):
    truth = rng.random(n) < share
    return np.where(truth, rng.random(n) < hit, rng.random(n) < false), truth


def test_repair_undoes_known_losses():
    assert np.isclose(repaired(0.35 * 0.4 + 0.65 * 0.05, 0.4, 0.05), 0.35)
    assert repaired(0.01, 0.4, 0.05) == 0


def test_interval_covers_the_truth():
    cover, naive, fixed = [], [], []
    for seed in range(12):
        rng = np.random.default_rng(seed)
        (cc, tc), (c, t) = fake(rng, 3000, 0.35, 0.03), fake(rng, 200_000, 0.35, 0.03)
        r = trial(rng, cc, tc, c, t, 0.35, 1000, reps=60)
        cover.append(r["covered"]); naive.append(r["naive"]); fixed.append(r["repaired"])
    assert np.mean(naive) < 0.16 and abs(np.mean(fixed) - 0.35) < 0.02
    assert 0.88 < np.mean(cover) <= 1


def test_hopeless_case_is_admitted():
    rng = np.random.default_rng(0)
    (cc, tc), (c, t) = fake(rng, 3000, 0.02, 0.0), fake(rng, 50_000, 0.02, 0.0)
    assert not trial(rng, cc, tc, c, t, 0.35, 1000, reps=5)["usable"]


def test_equal_false_ignores_a_shift():
    rng = np.random.default_rng(0); t = rng.random(20_000) < 0.3; s = rng.normal(size=20_000) + 2 * t
    assert at_equal_false(s, t) == at_equal_false(s - 5, t) and abs(at_equal_false(s, t)[0] - 0.64) < 0.03


def test_threshold_keeps_the_count():
    rng = np.random.default_rng(0); s = rng.normal(size=5000); t = rng.random(5000) < 0.27
    assert abs((s > threshold(s, t)).mean() - t.mean()) < 1e-3


def test_auc_and_wilson():
    assert auc(np.array([0.1, 0.4, 0.35, 0.8]), np.array([False, False, True, True])) == 0.75
    p, lo, hi = wilson(5, 50); assert lo < p < hi and abs(lo - 0.043) < 0.002 and abs(hi - 0.214) < 0.002

import numpy as np
import pytest

from blindspot.classical import best_folded, best_single, period_grid, single_events
from blindspot.config import CADENCE, N_CADENCES
from blindspot.prep import detrend
from blindspot.transit import duration_days, scaled_axis, transit_curve


@pytest.mark.parametrize("period,rp,b", [(1.2, 1.5, 0.0), (3.5, 11.0, 0.3), (12.0, 4.0, 0.7), (25.0, 9.0, 0.95), (4.0, 12.0, 1.02)])
def test_transit_matches_batman(period, rp, b):
    import batman
    mass, rad, u1, u2 = 0.95, 0.93, 0.3, 0.28
    a = scaled_axis(period, mass, rad)
    p = batman.TransitParams()
    p.t0, p.per, p.rp, p.a = 2.0, period, rp * 0.0091577 / rad, a
    p.inc, p.ecc, p.w = np.degrees(np.arccos(b / a)), 0.0, 90.0
    p.limb_dark, p.u = "quadratic", [u1, u2]
    t = np.arange(N_CADENCES) * CADENCE
    ref = batman.TransitModel(p, t, supersample_factor=7, exp_time=CADENCE * 6 / 7).light_curve(p)
    ours = transit_curve(N_CADENCES, 2.0, period, rp, b, mass, rad, u1, u2)
    depth = 1 - ref.min()
    assert depth > 0
    assert np.abs(ours - ref).max() < max(5e-6, 0.01 * depth)


def _noisy(period, rp, seed=0, sigma=3e-4):
    rng = np.random.default_rng(seed)
    f = transit_curve(N_CADENCES, 3.1, period, rp, 0.2, 1.0, 1.0, 0.3, 0.28)
    f = f * (1 + 0.004 * np.sin(np.arange(N_CADENCES) / 60)) + rng.normal(0, sigma, N_CADENCES)
    f[600:660] = np.nan
    return f.astype(np.float32)


def test_detrend_keeps_transit_and_normalises_noise():
    x, _, sigma = detrend(_noisy(8.0, 8.0))
    assert 2.5e-4 < sigma < 3.6e-4
    assert np.nanmin(x) < -10


def test_folded_search_finds_period():
    x, _, _ = detrend(_noisy(4.3, 2.6))
    score, epoch, p, _, n = best_folded(single_events(x), period_grid())
    assert score > 9 and n >= 5
    assert abs(p * CADENCE - 4.3) < 0.03
    assert abs(epoch * CADENCE - 3.1) < 0.1


def test_single_search_finds_lone_transit():
    x, _, _ = detrend(_noisy(40.0, 5.0))
    ses = single_events(x)
    score, centre, _ = best_single(ses)
    assert score > 8 and abs(centre * CADENCE - 3.1) < 0.1


def test_pure_noise_scores_low():
    x, _, _ = detrend(_noisy(8.0, 0.01, seed=3))
    assert best_single(single_events(x))[0] < 6


def test_duration_is_sensible():
    assert 12.5 < duration_days(365.25, 1.0, 0.0, 1.0, 1.0) * 24 < 13.5   # Earth: about 13 h


def test_vectorised_fold_equals_brute_force():
    x, _, _ = detrend(_noisy(6.1, 3.0, seed=5))
    ses, periods = single_events(x), period_grid()[::97]
    best = 0.0
    for p in periods:
        for row in ses:
            for e in range(int(np.ceil(p))):
                v = row[[int(t + 0.5) for t in np.arange(e, N_CADENCES - 0.5, p) if int(t + 0.5) < N_CADENCES]]
                v = v[~np.isnan(v)]
                if len(v) >= 2 and (v.sum() - v.max()) / (len(v) - 1) >= 0.5 * v.mean():
                    best = max(best, v.sum() / np.sqrt(len(v)))
    assert best_folded(ses, periods)[0] == pytest.approx(best, rel=1e-9)


def test_false_alarm_rate_is_calibrated():
    from blindspot.evaluate import false_alarm_rate
    null = np.random.default_rng(0).normal(size=4000)
    fresh = np.random.default_rng(1).normal(size=4000)
    assert np.mean(false_alarm_rate(fresh, null) <= 0.02) == pytest.approx(0.02, abs=0.008)
    assert false_alarm_rate(np.array([99.0]), null)[0] == pytest.approx(1 / 4001)


def test_claims_must_point_at_the_transit():
    from blindspot.detect import claim_is_right
    label, data = np.zeros(N_CADENCES, np.float32), np.ones(N_CADENCES, np.float32)
    label[[100, 101, 102, 500, 501, 502, 900, 901, 902]] = 1
    right = lambda epoch, period: claim_is_right(epoch, period, label, data)
    assert right(101.0, 0.0) and not right(300.0, 0.0)
    assert right(101.0, 400.0)              # right period
    assert right(101.0, 200.0)              # half the period: every other claim is right, 3 of 7
    assert not right(101.0, 130.0)          # wrong period, one lucky hit
    data[480:520] = 0; label[480:520] = 0   # a gap swallows the middle transit
    assert right(101.0, 400.0)


def test_one_star_never_sits_on_both_sides_of_a_split():
    from blindspot.prep import PROCESSED
    if not PROCESSED.exists():
        pytest.skip("needs the downloaded data")
    from blindspot.synth import FOLDS, Stars
    s = Stars()
    assert len(set(s.tic.tolist())) == len(s.tic)
    for k in range(FOLDS):
        held = set(s.tic[s.quiet[s.fold[s.quiet] == k]].tolist())
        assert not held & set(s.tic[s.quiet[s.fold[s.quiet] != k]].tolist())
    assert not set(s.quiet.tolist()) & set(np.flatnonzero(s.role != "quiet").tolist())   # catalogued objects are never trained on

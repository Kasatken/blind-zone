"""The repaired number of planets must be right on average when the answer is known, and silent when nothing can be known."""
import numpy as np

from blindspot.count import NAMES, rehearsal


def sky(rng, stars=400, per=20):
    """Hidden planets with a made-up network: big ones are always found, small ones almost never."""
    n = stars * per
    period, radius = np.exp(rng.uniform(np.log(0.5), np.log(30), n)), np.exp(rng.uniform(np.log(0.8), np.log(16), n))
    p = 1 / (1 + np.exp(-(np.log(radius / 3.2) * 4 - 0.4 * np.log(period / 5))))
    return np.column_stack([np.repeat(np.arange(stars), per), period, radius, rng.random(n) < p])


def test_repair_returns_the_hidden_number():
    out = {r["size"]: r for r in rehearsal(sky(np.random.default_rng(3)), reps=60)}
    for name in NAMES[2:]:
        r = out[name]
        assert r["usable"] > 0.9 and abs(r["repaired"] / r["true"] - 1) < 0.08 and r["covered"] > 0.85
    assert out["3.4-4.8"]["found"] < 0.85 * out["3.4-4.8"]["hidden"]


def test_smallest_planets_are_not_invented():
    r = {q["size"]: q for q in rehearsal(sky(np.random.default_rng(4)), reps=30)}["1.7-2.4"]
    assert r["found"] < 0.4 * r["hidden"] and r["usable"] < 0.9

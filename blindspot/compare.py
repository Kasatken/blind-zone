"""Do the new networks beat the first ones? Same stars, same hidden planets, same false-alarm budget.

  python -m blindspot.compare choose first scratch tuned main    # validation stars only, this is how the recipe was chosen
  python -m blindspot.compare first scratch tuned main           # held-out stars -> artifacts/compare/result.json
"""
import json, sys

import numpy as np

from .config import ARTIFACTS, SEED
from .detect import METHODS
from .evaluate import blank, detect, draw_grid_planet, load_net, located, make_batch, result, tune
from .synth import FOLDS, Stars
from .train import device

ALPHA = 0.02
GROUPS = dict(all=lambda P, r, n: n > 0, one=lambda P, r, n: n == 1, giants=lambda P, r, n: (r >= 6.8) & (P >= 20),
              one_giant=lambda P, r, n: (r >= 6.8) & (n == 1), neptunes=lambda P, r, n: (r >= 2.4) & (r < 4.8) & (P >= 4), small=lambda P, r, n: r < 2.4)


K, M = METHODS.index("neural"), len(METHODS)


def load(recipe, part):
    """Per fold: injections (star, period, radius, transits), rank among quiet stars, right time, and the quiet scores."""
    out = []
    for f in range(FOLDS):
        z = np.load(result("eval", f, recipe)); r, n = z[part], len(z["null_idx"])
        out.append(dict(r=r[:, [0, 1, 2, 4]], rank=np.rint(r[:, 5:5 + M] * (n + 1) - 1).astype(int), ok=r[:, 5 + M:5 + 2 * M] > 0, stars=z["null_idx"], null=z["null"][:, :, 0]))
    return out


def shares(sets, pick, method, weights):
    """Share of planets found, one value per row of star weights. The weights also move the false-alarm threshold."""
    num = den = 0.0
    for e, w in zip(sets, weights):
        n, m = len(e["stars"]), pick(*e["r"][:, 1:4].T)
        cum = np.cumsum(w[:, np.argsort(-e["null"][:, method], kind="stable")], 1)
        last = (np.c_[np.zeros(len(w)), cum] + 1 <= ALPHA * (n + 1)).sum(1) - 1               # highest rank still allowed
        at, t = np.searchsorted(e["stars"], e["r"][m, 0]), np.zeros((n, n + 1))
        good = e["ok"][m, method]; np.add.at(t, (at[good], e["rank"][m, method][good]), 1)
        c = np.cumsum(t, 1)
        num = num + np.where(last >= 0, np.einsum("rs,sr->r", w, c[:, np.maximum(last, 0)]), 0); den = den + w @ np.bincount(at, minlength=n)
    return num / den


def choose(recipes):
    """Share of hidden planets found around the 120 validation stars of every fold, at 2% and 5% of false alarms.

    The rule was fixed before the numbers were seen: the largest sum of the two, averaged over the folds.
    """
    dev, stars, out = device(), Stars(), {}
    for q in recipes:
        rows = []
        for f in range(FOLDS):
            cut, net = q == "first", load_net(f, recipe=q)
            base, cal, got = tune(net, stars, f, dev, cut=cut)
            rng = np.random.default_rng(SEED + f); val = rng.permutation(stars.quiet[stars.fold[stars.quiet] != f])[:120]
            x, _, res = blank(stars, val, cut); d0 = detect(net, x, res, dev, base, cal)
            rng, pick = np.random.default_rng(99), np.repeat(val, 8)
            p = np.stack([draw_grid_planet(rng, stars, i, (20.0, 30.0), (6.8, 16.0))[0] for i in pick])
            x, label, res = make_batch(stars.flux[pick], p, np.zeros(len(pick), bool), cut); d = detect(net, x, res, dev, base, cal)
            giants = ((d[:, K, 0] > np.quantile(d0[:, K, 0], 1 - ALPHA)) & located(d, label, x[:, 1])[:, K]).mean()
            rows.append((got["2%"]["neural"], got["5%"]["neural"], float(giants)))
        a = np.mean(rows, 0); out[q] = dict(at_2=a[0], at_5=a[1], rule=a[0] + a[1], giants=a[2], folds=rows)
        print(f"{q:8s} 2% {a[0]:.4f}  5% {a[1]:.4f}  rule {a[0] + a[1]:.4f}  giants {a[2]:.4f}", flush=True)
    print("chosen:", max(out, key=lambda q: out[q]["rule"]))
    (ARTIFACTS / "compare" / "validation.json").write_text(json.dumps(out, indent=1))


def main(recipes, reps=1000):
    rng, out = np.random.default_rng(SEED), {}
    sets = {q: {p: load(q, p) for p in ("rows", "giants")} for q in recipes}
    sizes = [len(e["stars"]) for e in sets[recipes[0]]["rows"]]
    one = [np.ones((1, n)) for n in sizes]; many = [rng.multinomial(n, np.full(n, 1 / n), reps).astype(float) for n in sizes]
    todo = [(k, "rows", v) for k, v in GROUPS.items()] + [("fresh_giants", "giants", GROUPS["all"])]
    ref = {}
    for q in recipes:
        for p in ("rows", "giants"):
            assert all(np.allclose(a["r"], b["r"]) for a, b in zip(sets[q][p], sets[recipes[0]][p])), "different planets were hidden"
        out[q] = {}
        for name, part, pick in todo:
            v, b = shares(sets[q][part], pick, K, one)[0], shares(sets[q][part], pick, K, many)
            ref.setdefault(name, (v, b))
            out[q][name] = dict(n=int(sum(pick(*e["r"][:, 1:4].T).sum() for e in sets[q][part])), neural=float(v), classic=float(shares(sets[q][part], pick, METHODS.index("classic"), one)[0]),
                                gain=[float(v - ref[name][0]), *np.percentile(b - ref[name][1], [2.5, 97.5]).tolist()])
        real = [o for f in range(FOLDS) for o in json.loads(result("real", f, q).read_text())]
        out[q]["real"] = {r: float(np.mean([o["far"]["neural"] <= ALPHA and o["located"]["neural"] for o in real if o["role"] == r])) for r in ("planet", "false_positive")}
    print(f"{'':14s}" + "".join(f"{q:>34s}" for q in recipes) + "   classic")
    for name, *_ in todo:
        print(f"{name:14s}" + "".join("{:>9.1%} ({:+.1%}: {:+.1%}…{:+.1%})".format(out[q][name]["neural"], *out[q][name]["gain"]) for q in recipes) + f"   {out[recipes[0]][name]['classic']:.1%}  n={out[recipes[0]][name]['n']}")
    print("known planets, false signals:", {q: {a: round(b, 3) for a, b in out[q]["real"].items()} for q in recipes})
    (ARTIFACTS / "compare" / "result.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    names = [a for a in sys.argv[1:] if a != "choose"] or ["first", "scratch", "tuned", "main"]
    (choose if "choose" in sys.argv[1:] else main)(names)

"""Injection-recovery on held-out stars, then the same detectors on real catalogued objects.

  python -m blindspot.evaluate FOLD [INJECTIONS_PER_STAR] [RECIPE]

Recipes are those of blindspot.train; results of any but `main` go to artifacts/compare.
"""
import csv, json, sys, time

import numpy as np
import torch

from .config import ARTIFACTS, CADENCE, CATALOGS, N_CADENCES, SEED
from .classical import period_grid
from .detect import METHODS, add_unions, calibrate, detect, located, run_classical, run_net, run_neural
from .model import TransitNet
from .synth import Stars, count_transits, draw_planet, make_batch, params_for, transit_label
from .train import device, sigmas, weights

P_RANGE, R_RANGE = (0.5, 30.0), (0.8, 16.0)


def result(kind, fold, recipe="main"):
    ext = "npz" if kind != "real" else "json"
    return ARTIFACTS / (f"{kind}_fold{fold}.{ext}" if recipe == "main" else f"compare/{kind}_{recipe}_fold{fold}.{ext}")


def load_net(fold, dev=None, recipe="main"):
    net = TransitNet()
    net.load_state_dict(torch.load(weights(fold, recipe), weights_only=True))
    return net.eval().to(dev or device())


def blank(stars, idx, cut=False):
    return make_batch(stars.flux[idx], np.zeros((len(idx), 9)), np.zeros(len(idx), bool), cut)


def false_alarm_rate(score, null):
    """Share of quiet stars that score at least this high (never below 1/(n+1))."""
    null = np.sort(null)
    return (len(null) - np.searchsorted(null, score, side="left") + 1) / (len(null) + 1)


def tune(net, stars, fold, dev, per_star=8, cut=False):
    """Folding offset, calibration and recall, all from training-side validation stars."""
    rng, grid = np.random.default_rng(SEED + fold), period_grid()
    val = rng.permutation(stars.quiet[stars.fold[stars.quiet] != fold])[:120]
    pick = np.repeat(val, per_star)
    params = np.stack([draw_grid_planet(rng, stars, i)[0] for i in pick])
    sets = [blank(stars, val, cut), make_batch(stars.flux[pick], params, np.zeros(len(pick), bool), cut)]
    cls = [run_classical(x[2], grid) for x in sets]
    out = [run_net(net, x[0], dev) for x in sets]
    best = (-1,)
    for base in (-5.0, -4.0, -3.0, -2.0, -1.0):
        four = [np.concatenate([c, run_neural(o[0], o[1].astype(float), x[0][:, 1].astype(float), grid, base)], 1)
                for c, o, x in zip(cls, out, sets)]
        cal = calibrate(four[0])
        a, d = (add_unions(f, cal) for f in four)
        ok = located(d, sets[1][1], sets[1][0][:, 1])
        rec = {f"{q:.0%}": dict(zip(METHODS, ((d[:, :, 0] > np.quantile(a[:, :, 0], 1 - q, axis=0)) & ok).mean(0).round(4).tolist()))
               for q in (0.02, 0.05)}
        best = max(best, (rec["2%"]["neural"] + rec["5%"]["neural"], base, cal, rec), key=lambda q: q[0])
    return best[1:]


def draw_grid_planet(rng, stars, i, pr=P_RANGE, rr=R_RANGE):
    """Uniform in log period and log radius; at least one transit must fall on real data."""
    while True:
        period, rp = np.exp(rng.uniform(*np.log(pr))), np.exp(rng.uniform(*np.log(rr)))
        t0, b = rng.uniform(0, period), rng.uniform(0, 1)
        p = params_for(stars, i, t0, period, rp, b)
        n = count_transits(stars.flux[i], t0, period, p[8]) if p[8] > 0 else 0
        if n >= 1:
            return p, n


def evaluate(fold, per_star=20, recipe="main"):
    cut = recipe == "first"
    t0, dev, stars, net = time.time(), device(), Stars(), load_net(fold, recipe=recipe)
    base, cal, val_recall = tune(net, stars, fold, dev, cut=cut)
    idx = stars.quiet[stars.fold[stars.quiet] == fold]
    null = blank(stars, idx, cut)
    d0 = detect(net, null[0], null[2], dev, base, cal)
    print(f"fold {fold}: base {base}, validation recall {json.dumps(val_recall)}, {len(idx)} held-out stars, {time.time() - t0:.0f}s", flush=True)

    def hide(rng, **where):
        """One planet per star: parameters, transits seen, false-alarm rate and rightness of every method."""
        drawn = [draw_grid_planet(rng, stars, i, **where) for i in idx]
        params = np.stack([d[0] for d in drawn])
        f, lab, res = make_batch(stars.flux[idx], params, np.zeros(len(idx), bool), cut)
        d = detect(net, f, res, dev, base, cal)
        ok = located(d, lab, f[:, 1])
        far = np.stack([false_alarm_rate(d[:, m, 0], d0[:, m, 0]) for m in range(len(METHODS))], 1)
        return np.column_stack([idx, params[:, 1], params[:, 2], params[:, 3], [x[1] for x in drawn], far, ok])

    rng, rows = np.random.default_rng(SEED + 100 + fold), []
    for rep in range(per_star):
        rows.append(hide(rng))
        if rep % 5 == 4:
            print(f"fold {fold}: {rep + 1}/{per_star} {time.time() - t0:.0f}s", flush=True)
    # fresh giants on long orbits, never looked at while the recipe was being chosen
    rng = np.random.default_rng(SEED + 500 + fold)
    giants = np.concatenate([hide(rng, pr=(20.0, 30.0), rr=(6.8, 16.0)) for _ in range(max(1, per_star // 4))])
    out = result("eval", fold, recipe); out.parent.mkdir(exist_ok=True)
    np.savez_compressed(out, rows=np.concatenate(rows), giants=giants, null=d0, null_idx=idx, base=base, cal=cal,
                        val_recall=json.dumps(val_recall))
    real(fold, stars, net, dev, base, cal, d0, recipe)


def real(fold, stars, net, dev, base, cal, d0, recipe="main"):
    """Catalogued planets and false positives: none of these stars were ever used for training."""
    toi = {}
    with open(CATALOGS / "toi.csv") as f:
        for r in csv.DictReader(f):
            if r["tfopwg_disp"] in ("KP", "CP", "FP") and r["pl_orbper"] and r["pl_tranmid"] and r["pl_trandurh"]:
                toi.setdefault(int(r["tid"]), []).append(r)
    idx = [i for i in np.flatnonzero(stars.role != "quiet") if stars.fold[i] == fold and int(stars.tic[i]) in toi]
    x, _, res = blank(stars, np.array(idx), recipe == "first")
    d = detect(net, x, res, dev, base, cal)
    out = []
    for j, i in enumerate(idx):
        label, n = np.zeros(N_CADENCES, np.float32), 0
        for r in toi[int(stars.tic[i])]:
            per, dur = float(r["pl_orbper"]), float(r["pl_trandurh"]) / 24
            if per <= 0:
                continue
            ep = (float(r["pl_tranmid"]) - 2457000.0 - stars.t0[i]) % per
            label = np.maximum(label, transit_label(N_CADENCES, ep, per, dur))
            n += count_transits(stars.flux[i], ep, per, dur)
        if n == 0:
            continue                                  # the planet did not transit in this sector
        ok = located(d[j:j + 1], label[None], x[j:j + 1, 1])[0]
        main = max(toi[int(stars.tic[i])], key=lambda r: float(r["pl_trandep"] or 0))
        out.append(dict(tic=int(stars.tic[i]), sector=int(stars.sector[i]), role=str(stars.role[i]),
                        toi=main["toi"], period=float(main["pl_orbper"]), radius=float(main["pl_rade"] or 0),
                        depth=float(main["pl_trandep"] or 0), tmag=float(stars.tmag[i]), transits=int(n),
                        far={m: float(false_alarm_rate(d[j:j + 1, k, 0], d0[:, k, 0])[0]) for k, m in enumerate(METHODS)},
                        located={m: bool(ok[k]) for k, m in enumerate(METHODS)}))
    result("real", fold, recipe).write_text(json.dumps(out))
    print(f"fold {fold}: real objects {len(out)}", flush=True)


if __name__ == "__main__":
    evaluate(int(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 20, sys.argv[3] if len(sys.argv) > 3 else "main")

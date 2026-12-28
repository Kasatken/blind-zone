"""Write everything the website needs: weights, star curves, thresholds, maps, parity fixtures."""
import csv, json

import numpy as np
import torch

from .config import ARTIFACTS, CADENCE, CATALOGS, ROOT, SEED
from .detect import METHODS, detect, located, run_net
from .evaluate import blank, load_net
from .summary import ALL, ALPHAS, P_EDGES, R_EDGES, bootstrap, found, groups, load
from .synth import FOLDS, Stars, make_batch, params_for

FOLD = 0                        # the site ships this network and only stars it has never seen
OUT, FIX = ROOT / "web/public/data", ROOT / "web/test"
GROUPS = ("1", "2", "3–5", "6+")


def fuse(net):
    """Fold batch norm into the convolutions: y = w * (g / s), bias = m_bias - mean * g / s."""
    sd, out = net.state_dict(), {}
    out["stem.weight"], out["stem.bias"] = sd["stem.weight"], sd["stem.bias"]
    for i in range(len(net.blocks)):
        for conv, norm in (("a", "na"), ("b", "nb")):
            q = f"blocks.{i}."
            g = sd[q + norm + ".weight"] / torch.sqrt(sd[q + norm + ".running_var"] + 1e-5)
            out[f"b{i}.{conv}.weight"] = sd[q + conv + ".weight"] * g[:, None, None]
            out[f"b{i}.{conv}.bias"] = sd[q + norm + ".bias"] - sd[q + norm + ".running_mean"] * g
    out["head.weight"], out["head.bias"] = sd["head.weight"], sd["head.bias"]
    return {k: v.cpu().numpy().astype(np.float32) for k, v in out.items()}


def write_net(net):
    layers, parts, off = [], [], 0
    for name, w in fuse(net).items():
        assert np.abs(w).max() < 65000
        layers.append(dict(name=name, shape=list(w.shape), offset=off)); off += w.size
        parts.append(w.astype("<f2").ravel())
    np.concatenate(parts).tofile(OUT / "net.bin")
    return dict(ch=net.stem.out_channels, k=5, dilations=[b.a.dilation[0] for b in net.blocks], layers=layers)


def main():
    folds = [k for k in range(FOLDS) if (ARTIFACTS / f"real_fold{k}.json").exists()]
    OUT.mkdir(parents=True, exist_ok=True); FIX.mkdir(parents=True, exist_ok=True)
    rng, stars, net = np.random.default_rng(SEED), Stars(), load_net(FOLD, "cpu")
    z = np.load(ARTIFACTS / f"eval_fold{FOLD}.npz"); base, d0, idx = float(z["base"]), z["null"], z["null_idx"]; cal = z["cal"]
    e = load(folds)

    # lab stars: a plain random draw, spread over brightness so noise levels differ
    # (stars that already raise an alarm on their own would answer for the planet, so they are skipped)
    calm = np.all([np.argsort(np.argsort(d0[:, k, 0])) < 0.95 * len(idx) for k in range(len(METHODS))], axis=0)
    order = idx[calm][np.argsort(stars.tmag[idx[calm]])]
    lab = [int(rng.choice(part)) for part in np.array_split(order, 12)]
    # game: planets that at least one method finds at 5% (otherwise there is nothing to see), and empty curves
    e0 = load([FOLD]); hit5, hit2 = found(e0, 0.05), found(e0, 0.02)
    free = ~np.isin(e0["star"], lab)
    game, used = [], set(lab)
    for lo, hi, need in ((8, 16, 1), (5, 8, 1), (3.4, 5, 2), (2.4, 3.4, 2), (1.7, 2.4, 1)):
        for j in rng.permutation(np.flatnonzero(free & hit5.any(1) & (e0["rp"] >= lo) & (e0["rp"] < hi))):
            if need and e0["star"][j] not in used:
                game.append(j); used.add(e0["star"][j]); need -= 1
    rounds = [(int(e0["star"][j]), j) for j in game] + [(int(i), None) for i in rng.permutation(idx) if i not in used][:3]
    rows = np.load(ARTIFACTS / f"eval_fold{FOLD}.npz")["rows"]

    toi = {}
    with open(CATALOGS / "toi.csv") as f:
        for r in csv.DictReader(f):
            toi.setdefault(int(r["tid"]), []).append(r)
    real = [o | dict(fold=k) for k in folds for o in json.loads((ARTIFACTS / f"real_fold{k}.json").read_text())]
    hosts = [o for o in real if o["fold"] == FOLD and o["role"] == "planet" and 0 < o["radius"] < 16]
    hosts = sorted(hosts, key=lambda o: o["radius"])
    hosts = [hosts[int(q * (len(hosts) - 1))] for q in (0.08, 0.3, 0.5, 0.75, 0.97)]
    tic_at = {int(t): i for i, t in enumerate(stars.tic)}

    curves, meta = [], []

    def add(i, kind, **kw):
        curves.append(stars.flux[i].astype("<f4"))
        meta.append(dict(tic=int(stars.tic[i]), sector=int(stars.sector[i]), kind=kind, tmag=round(float(stars.tmag[i]), 2),
                         teff=round(float(stars.teff[i]), 1), rad=round(float(stars.rad[i]), 6), mass=round(float(stars.mass[i]), 6), **kw))
        return len(meta) - 1

    for i in lab:
        add(i, "lab")
    for o in hosts:
        i = tic_at[o["tic"]]
        planets = [dict(toi=r["toi"], period=float(r["pl_orbper"]), dur=float(r["pl_trandurh"]) / 24,
                        t0=(float(r["pl_tranmid"]) - 2457000 - float(stars.t0[i])) % float(r["pl_orbper"]),
                        rp=float(r["pl_rade"] or 0))
                   for r in toi[o["tic"]] if r["tfopwg_disp"] in ("KP", "CP") and float(r["pl_orbper"] or 0) > 0]
        add(i, "real", planets=planets)

    # planet parameters are redrawn from the stored evaluation table by replaying the same generator
    replay = replay_params(stars, idx, len(rows) // len(idx))
    assert np.allclose(replay[:, 1], rows[:, 1]) and np.allclose(replay[:, 2], rows[:, 2])
    game_out = []
    for i, j in [rounds[q] for q in rng.permutation(len(rounds))]:
        p = None if j is None else dict(t0=float(replay[j][0]), period=float(replay[j][1]), rp=float(replay[j][2]), b=float(replay[j][3]))
        got = {m: bool(hit2[j, k]) for k, m in enumerate(METHODS)} if j is not None else \
              {m: bool((np.sort(d0[:, k, 0]) >= d0[np.flatnonzero(idx == i)[0], k, 0]).mean() > 0.02) for k, m in enumerate(METHODS)}
        game_out.append(dict(star=add(i, "game"), planet=p, right=got))

    pi, ri = np.digitize(e["period"], P_EDGES) - 1, np.digitize(e["rp"], R_EDGES) - 1
    n = np.zeros((len(P_EDGES) - 1, len(R_EDGES) - 1), int); np.add.at(n, (pi, ri), 1)
    frac = {m: [] for m in ALL}
    for a in ALPHAS:
        h = found(e, a)
        for k, m in enumerate(ALL):
            c = np.zeros(n.shape); np.add.at(c, (pi, ri), h[:, k]); frac[m].append((c / n).round(3).tolist())
    # two corners of the map where the methods differ most (chosen after looking at the map)
    corners = [(e["rp"] >= 2.4) & (e["rp"] < 4.8) & (e["period"] >= 4), (e["rp"] >= 6.8) & (e["period"] >= 20)]
    point, boot = bootstrap(e, ALPHAS, groups(e) + corners)
    ci = lambda v: [round(float(q), 4) for q in np.percentile(v, [2.5, 97.5])]
    by = {m: [[[round(float(point[i, g, k]), 4), *ci(boot[i, g, k])] for g in range(1, 5)] for i in range(len(ALPHAS))]
          for k, m in enumerate(ALL)}

    # headline numbers at 2%: the network against the best classical search
    i2, n_i = ALPHAS.index(0.02), METHODS.index("neural")
    # the rival is whichever classical search did best overall at that threshold
    rival = [max(("single", "bls", "classic"), key=lambda m: found(e, a)[:, METHODS.index(m)].mean()) for a in ALPHAS]
    c_i = METHODS.index(rival[i2])
    clean = load([k for k in folds if k != 0])          # fold 0 was seen while the method was being designed
    cp, cb = bootstrap(clean, (0.02,), groups(clean))

    def versus(p, b, g):
        return dict(both=round(float(p[g, -1]), 4), bothGain=ci(b[g, -1] - b[g, n_i]), net=round(float(p[g, n_i]), 4), classic=round(float(p[g, c_i]), 4), netCi=ci(b[g, n_i]), classicCi=ci(b[g, c_i]),
                    diff=round(float(p[g, n_i] - p[g, c_i]), 4), diffCi=ci(b[g, n_i] - b[g, c_i]))
    head = dict(all=versus(point[i2], boot[i2], 0), one=versus(point[i2], boot[i2], 1), many=versus(point[i2], boot[i2], 4),
                neptunes=versus(point[i2], boot[i2], 5), giants=versus(point[i2], boot[i2], 6),
                clean=versus(cp[0], cb[0], 0))
    sig = json.loads((ARTIFACTS / "signals.json").read_text()) if (ARTIFACTS / "signals.json").exists() else []

    # which star fades, from blindspot.vet; optional, it needs the target pixels
    vet = ARTIFACTS / "vet" / "real.json"
    verdict = {(r["tic"], r["toi"]): r["verdict"] for r in json.loads(vet.read_text())} if vet.exists() else {}
    form = ARTIFACTS / "shape" / "real.json"               # planet or two stars, from blindspot.shapenet; optional too
    shape = {(r["tic"], r["toi"]): r["shape"] for r in json.loads(form.read_text())} if form.exists() else {}

    # the repaired number of planets (blindspot.count) and what the new recipe changed (blindspot.compare)
    more = {k: json.loads(p.read_text()) for k, p in dict(count=ARTIFACTS / "count.json", recipes=ARTIFACTS / "compare" / "result.json").items() if p.exists()}

    site = dict(**more, head=head, rival=rival, signals=sig,
        net=write_net(net), base=base, cal=cal.tolist(), stars=meta, game=game_out,
        nulls={m: np.sort(d0[:, k, 0]).round(4).tolist() for k, m in enumerate(METHODS)},
        map=dict(p=P_EDGES, r=R_EDGES, alphas=ALPHAS, n=n.tolist(), frac=frac),
        byTransits=dict(groups=list(GROUPS), n=[int(np.sum(g)) for g in groups(e)[1:]], stat=by),
        real=[dict(tic=o["tic"], toi=o["toi"], role=o["role"], period=round(o["period"], 3), radius=round(o["radius"], 2), transits=o["transits"],
                   far={m: round(o["far"][m], 4) for m in METHODS}, ok=o["located"],
                   **({"pixels": verdict[o["tic"], o["toi"]]} if (o["tic"], o["toi"]) in verdict else {}),
                   **({"shape": shape[o["tic"], o["toi"]]} if (o["tic"], o["toi"]) in shape else {})) for o in real],
        totals=dict(injections=len(e["star"]), stars=int(len(np.unique(e["star"])))))
    (OUT / "site.json").write_text(json.dumps(site, separators=(",", ":"), allow_nan=False))
    np.stack(curves).tofile(OUT / "curves.bin")

    # numbers the TypeScript port must reproduce
    fx = []
    for s, (per, rp) in zip(lab[::3], ((4.3, 3.0), (17.0, 6.0), (1.1, 1.6), (26.0, 12.0))):
        par = params_for(stars, s, 0.6 * per, per, rp, 0.3)
        feats, label, resid = make_batch(stars.flux[[s]], par[None], np.zeros(1, bool))
        cad, star = run_net(net, feats, "cpu"); d = detect(net, feats, resid, "cpu", base, cal)[0]
        fx.append(dict(star=lab.index(s), planet=dict(t0=0.6 * per, period=per, rp=rp, b=0.3),
                       resid=np.nan_to_num(resid[0], nan=-999).round(5).tolist(), label=np.flatnonzero(label[0]).tolist(),
                       cad=cad[0].round(4).tolist(), starLogit=float(star[0]),
                       det={m: d[k].tolist() for k, m in enumerate(METHODS)},
                       ok=dict(zip(METHODS, located(d[None], label, feats[:, 1])[0].tolist()))))
    (FIX / "fixtures.json").write_text(json.dumps(fx))
    print("rivals", rival, "| 2%:", json.dumps(head))
    print("folds", folds, "site.json", (OUT / "site.json").stat().st_size // 1024, "KB; stars", len(meta), "; rounds", len(game_out), "; real", len(real))


def replay_params(stars, idx, reps):
    from .evaluate import draw_grid_planet
    rng = np.random.default_rng(SEED + 100 + FOLD)
    return np.concatenate([np.stack([draw_grid_planet(rng, stars, i)[0] for i in idx]) for _ in range(reps)])


if __name__ == "__main__":
    main()

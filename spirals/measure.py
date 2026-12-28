"""How many spirals does a machine lose with distance, and can the count be repaired?

  python -m spirals.measure

Everything is measured on test galaxies that no network has seen. Truth is the volunteers' answer on the sharp picture.
"""
import json

import numpy as np
import torch

from .config import ARTIFACTS, MIN_SHARP, SEED, SHARP
from .data import CALIBRATE, TEST, Galaxies
from .far import UNIT, move
from .net import SpiralNet
from .train import auc, device, predict

KINDS = ("plain", "hardened")
SHARPNESS = (7.8, 6.5, 5.5, 4.5, 3.7, 3.0, 2.5, 2.1, 1.7, 1.3)
DIMS = (1.0, 2.0, 4.0, 6.0)
LEAST = 0.05            # a network that finds spirals hardly more often than it invents them cannot be repaired


def load(kind, dev=None):
    net = SpiralNet(); net.load_state_dict(torch.load(ARTIFACTS / f"{kind}.pt", weights_only=True))
    return net.eval().to(dev or device())


def tensors(g, i, dev):
    return torch.from_numpy(np.asarray(g.pictures[np.sort(i)])).to(dev).float() / 255, torch.from_numpy(g.sharp[np.sort(i)]).to(dev)


def scores(nets, x, q, seed=SEED):
    """{kind: (sharpness, dim, galaxy)} logits of the same galaxies at every distance and noise level."""
    out = {k: np.zeros((len(SHARPNESS), len(DIMS), len(x)), np.float32) for k in nets}
    gen = torch.Generator().manual_seed(seed)
    white = torch.randn(x.shape, generator=gen).to(x.device)
    for a, t in enumerate(SHARPNESS):
        for b, d in enumerate(DIMS):
            y = torch.cat([move(x[i:i + 512], q[i:i + 512], torch.full_like(q[i:i + 512], t), torch.full_like(q[i:i + 512], d), white[i:i + 512])
                           for i in range(0, len(x), 512)])
            for k, net in nets.items():
                out[k][a, b] = predict(net, y)
    return out


def threshold(score, truth):
    """The cut at which the number of claimed spirals equals the number of real ones."""
    return float(np.quantile(score, 1 - truth.mean()))


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [float(p), float((p + z * z / (2 * n) - h) / d), float((p + z * z / (2 * n) + h) / d)]


def repaired(seen, hit, false):
    """True share from the claimed one: seen = share * hit + (1 - share) * false."""
    return np.clip((seen - false) / np.maximum(hit - false, 1e-6), 0, 1)


def trial(rng, claim_cal, truth_cal, claim, truth, share, n, weight=None, reps=200, boot=200):
    """Populations of `n` galaxies with a known share of spirals: naive count, repaired count, and its 95% interval."""
    sp, no = np.flatnonzero(truth), np.flatnonzero(~truth)
    cs, cn = claim_cal[truth_cal], claim_cal[~truth_cal]
    usable = bool(cs.mean() - cn.mean() >= LEAST)
    w = None if weight is None else weight[sp] / weight[sp].sum()
    m, rows = int(round(share * n)), []
    for _ in range(reps):
        c = np.r_[claim[rng.choice(sp, m, p=w)], claim[rng.choice(no, n - m)]]
        fix = repaired(c.mean(), cs.mean(), cn.mean())
        # uncertainty of the population and of the calibration galaxies together
        b = repaired(rng.binomial(n, c.mean(), boot) / n, rng.binomial(len(cs), cs.mean(), boot) / len(cs), rng.binomial(len(cn), cn.mean(), boot) / len(cn))
        rows.append((c.mean(), fix, *np.percentile(b, [2.5, 97.5])))
    r = np.array(rows)
    return dict(share=share, usable=usable, naive=float(r[:, 0].mean()), repaired=float(r[:, 1].mean()), low=float(r[:, 2].mean()), high=float(r[:, 3].mean()),
                covered=float(((r[:, 2] <= share) & (share <= r[:, 3])).mean()))


def at_equal_false(score, truth, false=0.05):
    """Share of spirals found when the cut lets exactly this share of false ones through: what the network sees, habits aside."""
    return wilson(int((score[truth] > np.quantile(score[~truth], 1 - false)).sum()), int(truth.sum()))


def six_numbers(g, i, sharp, seed):
    """Brightness, concentration (twice), size, flattening and peak of the blurred spot: no arms, only the overall look."""
    x, q = tensors(g, i, torch.device("cpu"))
    p = move(x, q, torch.full_like(q, sharp), torch.ones_like(q), torch.randn(x.shape, generator=torch.Generator().manual_seed(seed))).numpy()
    c = (np.arange(p.shape[1]) - p.shape[1] / 2 + 0.5) / UNIT
    X, Y = np.meshgrid(c, c); r = np.hypot(X, Y)
    f = np.clip(p - np.median(p[:, :12], (1, 2))[:, None, None], 0, None) * (r < 1.6)
    s = f.sum((1, 2)); xx, yy, xy = ((f * w).sum((1, 2)) / s for w in (X * X, Y * Y, X * Y)); d = np.sqrt((xx - yy) ** 2 + 4 * xy ** 2)
    return np.c_[s / 1e3, (f * (r < 0.4)).sum((1, 2)) / s, (f * (r < 0.8)).sum((1, 2)) / s, xx + yy, (xx + yy - d) / (xx + yy + d), f.max((1, 2))]


def overall_look(g, cal, test, truth_cal, truth, sharp):
    """How far a simple quadratic rule on those six numbers gets, for comparison with the networks."""
    a, b = six_numbers(g, cal, sharp, 0), six_numbers(g, test, sharp, 1)
    m, s = a.mean(0), a.std(0)
    def terms(v):
        u = (v - m) / s
        return np.c_[np.ones(len(u)), u, u ** 2, *[u[:, k:k + 1] * u[:, k + 1:] for k in range(5)]]
    A = terms(a)
    return auc(terms(b) @ np.linalg.solve(A.T @ A + 0.1 * np.eye(A.shape[1]), A.T @ (2.0 * truth_cal - 1)), truth)


def main():
    dev, g, rng = device(), Galaxies(), np.random.default_rng(SEED)
    nets = {k: load(k, dev) for k in KINDS}
    cal, test = (np.sort(g.pick(s, SHARP)) for s in (CALIBRATE, TEST))
    truth_cal, truth = g.spiral[cal], g.spiral[test]
    (xc, qc), (xt, qt) = tensors(g, cal, dev), tensors(g, test, dev)
    s0c, s0t = {k: predict(n, xc) for k, n in nets.items()}, {k: predict(n, xt) for k, n in nets.items()}
    far_c, far_t = scores(nets, xc, qc, SEED + 1), scores(nets, xt, qt, SEED + 2)
    out = dict(sharpness=SHARPNESS, dims=DIMS, test=len(test), spirals=int(truth.sum()), calibration=len(cal), nets={})
    for k in KINDS:
        cut = threshold(s0c[k], truth_cal)                       # one cut per network, set on sharp calibration pictures
        claim = far_t[k] > cut
        hit = [[wilson(int(c[truth].sum()), int(truth.sum())) for c in row] for row in claim]
        false = [[wilson(int(c[~truth].sum()), int((~truth).sum())) for c in row] for row in claim]
        out["nets"][k] = dict(cut=cut, sharp=dict(auc=auc(s0t[k], truth), hit=wilson(int((s0t[k][truth] > cut).sum()), int(truth.sum())),
                                                  false=wilson(int((s0t[k][~truth] > cut).sum()), int((~truth).sum()))),
                              auc=[[auc(c, truth) for c in row] for row in far_t[k]], equal=[[at_equal_false(c, truth) for c in row] for row in far_t[k]], hit=hit, false=false,
                              share=[[float(c.mean()) for c in row] for row in claim])
        print(f"\n{k}: sharp AUC {out['nets'][k]['sharp']['auc']:.3f}, hit {out['nets'][k]['sharp']['hit'][0]:.2f}, false {out['nets'][k]['sharp']['false'][0]:.3f}")
        for a, t in enumerate(SHARPNESS):
            print(f"  sharpness {t:3.1f}  hit " + " ".join(f"{h[0]:.2f}" for h in hit[a]) + "  false " + " ".join(f"{h[0]:.3f}" for h in false[a]) +
                  "  AUC " + " ".join(f"{v:.3f}" for v in out["nets"][k]["auc"][a]))
        # the count and its repair, at the noise of the original survey
        fix = []
        for a, t in enumerate(SHARPNESS):
            cc = far_c[k][a, 0] > cut
            for share in (0.1, 0.35, 0.6):
                fix.append(dict(sharpness=t, **trial(rng, cc, truth_cal, claim[a, 0], truth, share, 1000)))
        out["nets"][k]["repair"] = fix
        # stress: distant spirals of another kind than the calibration ones
        kinds = dict(tight=g.tight[test] > 0.5, loose=g.loose[test] > 0.3, clear=g.label[test] > 0.75, faint=(g.label[test] >= 0.5) & (g.label[test] < 0.65))
        out["nets"][k]["stress"] = [dict(kind=name, galaxies=int((m & truth).sum()), sharpness=t, **trial(rng, far_c[k][a, 0] > cut, truth_cal, claim[a, 0], truth, 0.35, 1000, m.astype(float)))
                                    for name, m in kinds.items() for a, t in enumerate(SHARPNESS) if t in (5.5, 3.7, 2.5)]
    out["look"] = overall_look(g, cal, test, truth_cal, truth, MIN_SHARP)
    # the same effect in the volunteers' own answers: real pictures, no simulation
    e = [1.3, 3, 3.5, 4, 4.5, 5, 5.5, 6, 6.5, 7, 7.8, 9, 11, 30]
    out["volunteers"] = [dict(low=a, high=b, sharpness=float(np.median(g.sharp[m])), n=int(m.sum()), share=wilson(int(g.spiral[m].sum()), int(m.sum())))
                         for a, b in zip(e[:-1], e[1:]) if (m := (g.sharp >= a) & (g.sharp < b)).any()]
    (ARTIFACTS / "measure.json").write_text(json.dumps(out, indent=1))
    np.savez_compressed(ARTIFACTS / "scores.npz", test=test, truth=truth, **{f"{k}_{n}": v for k in KINDS for n, v in (("sharp", s0t[k]), ("far", far_t[k]))})
    for k in KINDS:
        print("\nrepair,", k)
        for r in out["nets"][k]["repair"]:
            print("  sharpness {sharpness:3.1f} true {share:.2f} naive {naive:.3f} repaired {repaired:.3f} [{low:.2f}, {high:.2f}] covered {covered:.0%}".format(**r) + ("" if r["usable"] else "  NOT USABLE"))
        for r in out["nets"][k]["stress"]:
            print("  stress {kind:6s} n {galaxies:4d} sharpness {sharpness:3.1f} true {share:.2f} naive {naive:.3f} repaired {repaired:.3f} covered {covered:.0%}".format(**r))
    print("\nsix simple numbers at the far end: AUC", round(out["look"], 3))


if __name__ == "__main__":
    main()

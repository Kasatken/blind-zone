"""Third stage: a small network that looks at the portrait of a dip and says how much it resembles a planet.

  python -m blindspot.shapenet study    # five-fold comparison on the training stars only
  python -m blindspot.shapenet final    # one look at the 454 test objects -> artifacts/shape/

Four ways are compared: a rule on plain numbers, a network trained on real examples, on synthetic ones, and one that
learned on synthetic examples first and was then fine-tuned on real ones.
"""
import copy, json, sys, zlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .config import ARTIFACTS, CACHE, SEED

OUT, FOLDS, KEEP = ARTIFACTS / "shape", 5, 0.95          # the cut is set to keep this share of training planets
WAYS = ("numbers", "real", "synthetic", "tuned")
# Depth, signal to noise, period and duration are left out on purpose: confirmed planets are the easy, deep ones, so a
# network would learn how the catalogue was made instead of what a planet looks like. Kept: size if it were a planet,
# duration against the expected one, the star itself, odd-even difference, the second dip.
PHYSICAL = (4, 5, 6, 7, 8, 9, 10, 11)


class ShapeNet(nn.Module):
    def __init__(self, plain=len(PHYSICAL), drop=0.3):
        super().__init__()
        self.close = nn.Sequential(nn.Conv1d(4, 24, 5, padding=2), nn.ReLU(), nn.Conv1d(24, 24, 5, padding=2), nn.ReLU(), nn.MaxPool1d(2),
                                   nn.Conv1d(24, 32, 5, padding=2), nn.ReLU(), nn.MaxPool1d(2), nn.Flatten(), nn.Linear(320, 32), nn.ReLU())
        self.orbit = nn.Sequential(nn.Conv1d(1, 12, 7, stride=2, padding=3), nn.ReLU(), nn.Conv1d(12, 16, 5, stride=2, padding=2), nn.ReLU())
        self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(32 + 32 + plain, 48), nn.ReLU(), nn.Dropout(drop), nn.Linear(48, 1))

    def forward(self, close, orbit, plain):
        o = self.orbit(orbit)
        return self.head(torch.cat([self.close(close), o.mean(2), o.amax(2), plain], 1))[:, 0]


class Numbers(nn.Module):
    """The baseline: a quadratic rule on the plain numbers alone, no curve at all."""
    def __init__(self, plain=len(PHYSICAL)):
        super().__init__()
        self.rule = nn.Linear(2 * plain, 1)

    def forward(self, close, orbit, plain):
        return self.rule(torch.cat([plain, plain ** 2 / 3], 1))[:, 0]


class Set:
    def __init__(self, z, pick, scale=None):
        t = lambda v: torch.from_numpy(np.asarray(v[pick], np.float32))
        # shapes only: the errors of the curves would again tell how noticeable the dip is, and they add nothing
        self.close, self.orbit, self.y = t(z["close"])[:, :4], t(z["orbit"])[:, :1], t(z["planet"])
        p = np.asarray(z["plain"][pick][:, PHYSICAL], np.float32)
        self.snr = np.asarray(z["plain"][pick][:, 1])
        self.scale = scale or (p.mean(0), p.std(0) + 1e-3)
        self.plain = torch.from_numpy(np.clip((p - self.scale[0]) / self.scale[1], -4, 4))

    def __len__(self):
        return len(self.y)

    def parts(self, i):
        return self.close[i], self.orbit[i], self.plain[i]


def mirror(close, orbit, rng):
    """Time can run backwards, and odd dips can be called even: neither changes the answer."""
    if rng.random() < 0.5:
        n = orbit.shape[2] - 1                                     # the main dip sits at a quarter of the picture
        close, orbit = close.flip(2), orbit[:, :, [(n // 2 - k) % n for k in range(n)] + [n // 2]]
    if rng.random() < 0.5:
        close = close[:, [0, 2, 1, 3]]
    return close, orbit


def fit(net, data, weight, epochs, lr, rng, batch=128, decay=0.02):
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=decay)
    p, steps = weight / weight.sum(), max(1, int(epochs * min(len(data), (weight > 0).sum()) / batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps + 1, pct_start=0.15)
    net.train()
    for _ in range(steps):
        i = torch.from_numpy(rng.choice(len(data), batch, p=p))
        c, o, q = data.parts(i); c, o = mirror(c, o, rng)
        loss = F.binary_cross_entropy_with_logits(net(c, o, q + 0.05 * torch.randn_like(q)), data.y[i] * 0.96 + 0.02)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    return net.eval()


@torch.no_grad()
def score(net, data):
    return net(*data.parts(slice(None))).numpy()


def balanced(tic, y):
    """Every star counts once however many sectors it has, and both classes weigh the same."""
    _, inv, n = np.unique(tic, return_inverse=True, return_counts=True)
    w = 1.0 / n[inv]
    return w * np.where(y, 0.5 / w[y].sum(), 0.5 / w[~y].sum())


def fold_of(tic):
    return np.array([zlib.crc32(str(t).encode()) % FOLDS for t in tic])


def auc(s, y):
    r = np.empty(len(s)); r[np.argsort(s, kind="stable")] = np.arange(1, len(s) + 1)
    return float((r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def learn(way, real, w, synth, seed, base=None):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    if way == "numbers":
        return fit(Numbers(), real, w, 60, 1e-2, rng)
    if way == "real":
        return fit(ShapeNet(), real, w, 40, 2e-3, rng)
    if way == "synthetic":
        return fit(ShapeNet(), synth, np.ones(len(synth)), 12, 2e-3, rng)
    return fit(copy.deepcopy(base), real, w, 25, 7e-4, rng)


def per_star(tic, s, y):
    """Average over the sectors of a star."""
    t, first, inv = np.unique(tic, return_index=True, return_inverse=True)
    return np.bincount(inv, s) / np.bincount(inv), y[first], t


def _fold(job):
    f, repeats = job
    torch.set_num_threads(2)
    z, s = dict(np.load(CACHE / "portraits.npz")), dict(np.load(CACHE / "synthetic.npz"))
    train = np.flatnonzero(~z["test"]); fold = fold_of(z["tic"][train])
    a, b = train[fold != f], train[fold == f]
    real = Set(z, a); held, synth = Set(z, b, real.scale), Set(s, np.arange(len(s["planet"])), real.scale)
    w = balanced(z["tic"][a], z["planet"][a].astype(bool))
    got, nets = {k: np.zeros(len(b)) for k in WAYS}, {k: [] for k in WAYS}
    for r in range(repeats):
        base = None
        for way in WAYS:
            net = learn(way, real, w, synth, SEED + 100 * f + r, base)
            base = net if way == "synthetic" else base
            got[way] += score(net, held) / repeats
            nets[way].append((net, real.scale))
    return fold == f, got, nets


def cross(z, repeats=3):
    """Out-of-fold scores of the training stars for every way, and the networks themselves."""
    train = ~z["test"]; tic, y = z["tic"][train], z["planet"][train].astype(bool)
    oof, nets = {k: np.zeros(len(tic)) for k in WAYS}, {k: [] for k in WAYS}
    with ProcessPoolExecutor(FOLDS) as ex:
        for here, got, some in ex.map(_fold, [(f, repeats) for f in range(FOLDS)]):
            for k in WAYS:
                oof[k][here] = got[k]; nets[k] += some[k]
    return tic, y, oof, nets


def study():
    z = dict(np.load(CACHE / "portraits.npz"))
    tic, y, oof, _ = cross(z)
    note = z["note"][~z["test"]]
    for k in WAYS:
        v, t, stars = per_star(tic, oof[k], y); kinds = {n: per_star(tic[(note == n) | y], oof[k][(note == n) | y], y[(note == n) | y])[:2] for n in ("neighbour", "binary", "other")}
        cut = np.quantile(v[t], 1 - KEEP)
        print(f"{k:10s} AUC {auc(v, t):.3f} | at {KEEP:.0%} of planets kept, false signals removed {np.mean(v[~t] <= cut):.1%} | AUC against " +
              ", ".join(f"{n} {auc(*q):.3f}" for n, q in kinds.items()))
        # inside narrow groups of equal signal to noise nothing can be guessed from how noticeable the dip is
        q = per_star(tic, z["plain"][~z["test"]][:, 1], y)[0]; e = np.quantile(q, [0, 0.25, 0.5, 0.75, 1])
        print("           AUC in groups of equal signal to noise:", *[f"{auc(v[m], t[m]):.3f}" for a, b in zip(e[:-1], e[1:]) if (m := (q >= a) & (q <= b)).any()])
    print("stars", len(stars), "planets", int(t.sum()), "| signal to noise alone: AUC", round(auc(q, t), 3))


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0, 1.0
    p, d = k / n, 1 + z * z / n
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return p, (p + z * z / (2 * n) - h) / d, (p + z * z / (2 * n) + h) / d


def final():
    """Networks and cuts come from the training stars; the test objects are only scored here."""
    z = dict(np.load(CACHE / "portraits.npz"))
    tic, y, oof, nets = cross(z)
    test = np.flatnonzero(z["test"]); objs = json.loads((ARTIFACTS / "vet" / "real.json").read_text())
    at = {int(t): i for i, t in enumerate(z["tic"][test])}
    result, scores, cuts = {}, {}, {}
    for k in WAYS:
        v, t, _ = per_star(tic, oof[k], y); cuts[k] = float(np.quantile(v[t], 1 - KEEP))
        scores[k] = np.mean([score(n, Set(z, test, sc)) for n, sc in nets[k]], 0)
        yt = z["planet"][test].astype(bool)
        result[k] = dict(train_auc=auc(v, t), test_auc=auc(scores[k], yt), cut=cuts[k], removed=wilson(int((scores[k][~yt] <= cuts[k]).sum()), int((~yt).sum())),
                         lost=wilson(int((scores[k][yt] <= cuts[k]).sum()), int(yt.sum())),
                         by_note={n: wilson(int((scores[k][(z["note"][test] == n) & ~yt] <= cuts[k]).sum()), int(((z["note"][test] == n) & ~yt).sum())) for n in ("neighbour", "binary", "other")})
    rows = [{q: o[q] for q in ("tic", "toi", "sector", "role", "fold", "flagged", "tmag", "depth", "period")} | dict(pixels=o["verdict"], note=str(z["note"][test][at[o["tic"]]]) if o["tic"] in at else "",
            score=float(scores["tuned"][at[o["tic"]]]) if o["tic"] in at else None, shape=("unclear" if o["tic"] not in at else "binary" if scores["tuned"][at[o["tic"]]] <= cuts["tuned"] else "planet")) for o in objs]
    chain = {"Сеть-искатель": lambda o: o["flagged"], "и снимки": lambda o: o["flagged"] and o["pixels"] != "neighbour", "и форма провала": lambda o: o["flagged"] and o["pixels"] != "neighbour" and o["shape"] != "binary"}
    role = {r: [o for o in rows if o["role"] == r] for r in ("planet", "false_positive")}
    result["chain"] = {n: {r: [sum(map(f, q)), *wilson(sum(map(f, q)), len(q))] for r, q in role.items()} for n, f in chain.items()}
    # does fine-tuning help? the same resampled objects for both ways
    rng, gain = np.random.default_rng(SEED), {}
    for other in ("real", "synthetic", "numbers"):
        d = []
        for _ in range(2000):
            i = rng.integers(0, len(yt), len(yt)); d.append(auc(scores["tuned"][i], yt[i]) - auc(scores[other][i], yt[i]))
        gain[other] = [result["tuned"]["test_auc"] - result[other]["test_auc"], *np.percentile(d, [2.5, 97.5])]
    result["gain"] = {k: [float(x) for x in v] for k, v in gain.items()}
    # other points on the same scale, for whoever prefers to lose fewer planets
    v, t, _ = per_star(tic, oof["tuned"], y); result["keeps"] = []
    for keep in (0.9, 0.95, 0.98, 0.99):
        cut = np.quantile(v[t], 1 - keep); left = lambda o: o["flagged"] and o["pixels"] != "neighbour" and not (o["score"] is not None and o["score"] <= cut)
        result["keeps"].append(dict(keep=keep, removed=float((scores["tuned"][~yt] <= cut).mean()), lost=float((scores["tuned"][yt] <= cut).mean()), **{r: sum(map(left, q)) for r, q in role.items()}))
    OUT.mkdir(parents=True, exist_ok=True)
    short = lambda v: {a: short(b) for a, b in v.items()} if isinstance(v, dict) else [short(a) for a in v] if isinstance(v, (list, tuple)) else round(v, 4) if isinstance(v, float) else v
    (OUT / "real.json").write_text(json.dumps(short(rows), indent=1)); (OUT / "result.json").write_text(json.dumps(short(result), indent=1, ensure_ascii=False))
    torch.save([dict(weights=n.state_dict(), mean=torch.tensor(sc[0]), std=torch.tensor(sc[1])) for n, sc in nets["tuned"]], OUT / "nets.pt")
    print(json.dumps(short(result), indent=1, ensure_ascii=False))


if __name__ == "__main__":
    {"study": study, "final": lambda: final()}[sys.argv[1]]()

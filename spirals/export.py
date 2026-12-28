"""Everything the site needs: both networks, a few test galaxies and the measured curves.

  python -m spirals.export
"""
import base64, json

import numpy as np
import torch

from .config import ARTIFACTS, FIXTURES, NOISE, SEED, SHARP, SITE, STAR
from .data import TEST, Galaxies
from .far import UNIT, move
from .measure import KINDS, load
from .net import SpiralNet
from .train import auc

OUT = SITE


def fused(net):
    """Convolutions with batch normalisation folded in: (weight, bias, stride)."""
    out, sd = [], net.body
    def take(seq):
        c, b = seq[0], seq[1]
        g = b.weight / (b.running_var + b.eps) ** 0.5
        out.append((c.weight * g[:, None, None, None], b.bias - b.running_mean * g, c.stride[0]))
    for m in sd:
        if hasattr(m, "a"):
            take(m.a); take(m.b)
        elif isinstance(m, torch.nn.Sequential):
            take(m)
    return out


def write_net(net, path):
    blob, convs = b"", []
    for w, b, s in fused(net):
        w, b = w.detach().numpy().astype("<f4"), b.detach().numpy().astype("<f4")
        scale = np.abs(w).max((1, 2, 3)) / 127
        q = np.rint(w / scale[:, None, None, None]).astype(np.int8).tobytes()
        blob += q + b"\0" * (-len(q) % 4) + scale.astype("<f4").tobytes() + b.tobytes()
        convs.append({"in": w.shape[1], "out": w.shape[0], "k": w.shape[2], "stride": s})
    blob += net.head.weight.detach().numpy().astype("<f4").tobytes() + net.head.bias.detach().numpy().astype("<f4").tobytes()
    path.write_bytes(blob)
    return dict(convs=convs, head=net.head.weight.shape[1])


def rounded(net):
    """The same network with the weights the browser gets, to check that rounding costs nothing."""
    new = SpiralNet(); new.load_state_dict(net.state_dict())
    with torch.no_grad():
        for m in new.modules():
            if isinstance(m, torch.nn.Conv2d):
                s = m.weight.abs().amax((1, 2, 3), keepdim=True) / 127
                m.weight.copy_(torch.round(m.weight / s) * s)
    return new.eval()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    g, rng, m = Galaxies(), np.random.default_rng(SEED), json.loads((ARTIFACTS / "measure.json").read_text())
    nets = {k: load(k, torch.device("cpu")) for k in KINDS}
    test = g.pick(TEST, 9.0)
    # drawn at random, so the page shows failures as well as successes
    spirals, others = (np.sort(rng.choice(test[c], n, replace=False)) for c, n in ((g.label[test] > 0.8, 9), (g.label[test] < 0.05, 3)))
    show = np.r_[spirals, others]
    x = np.asarray(g.pictures[show])
    x.tofile(OUT / "galaxies.bin")
    meta = dict(unit=UNIT, star=STAR, noise=NOISE, nets={k: write_net(n, OUT / f"{k}.bin") | dict(cut=m["nets"][k]["cut"]) for k, n in nets.items()},
                galaxies=[dict(id=str(g.id[i]).removesuffix(".jpg"), sharp=round(float(g.sharp[i]), 3), label=round(float(g.label[i]), 3), ra=round(float(g.ra[i]), 5), dec=round(float(g.dec[i]), 5)) for i in show])
    keep = {k: {q: m["nets"][k][q] for q in ("sharp", "hit", "false", "equal", "auc", "repair", "stress")} for k in KINDS}
    short = lambda v: {a: short(b) for a, b in v.items()} if isinstance(v, dict) else [short(a) for a in v] if isinstance(v, list) else round(v, 4) if isinstance(v, float) else v
    meta["measure"] = short(dict(sharpness=m["sharpness"], dims=m["dims"], test=m["test"], spirals=m["spirals"], calibration=m["calibration"], volunteers=m["volunteers"], look=m["look"], nets=keep))
    (OUT / "site.json").write_text(json.dumps(meta, separators=(",", ":"), ensure_ascii=False))
    # what JavaScript must reproduce
    pack = lambda t: base64.b64encode(t.flatten().numpy().astype("<f4").tobytes()).decode()
    fx, light = [], {k: rounded(n) for k, n in nets.items()}
    for i, (t, d) in zip((0, 4, 8, 10), ((4.0, 1.0), (2.5, 3.0), (1.6, 6.0), (6.0, 1.0))):
        white = torch.randn(1, 128, 128, generator=torch.Generator().manual_seed(i))
        p, q = torch.from_numpy(x[i:i + 1]).float() / 255, torch.tensor([float(np.float32(meta["galaxies"][i]["sharp"]))])
        y = move(p, q, torch.tensor([t]), torch.tensor([d]), white)
        with torch.no_grad():
            fx.append(dict(galaxy=i, target=t, dim=d, white=pack(white), moved=pack(y),
                           scores={k: float(n(y)[0]) for k, n in nets.items()}, light={k: float(n(y)[0]) for k, n in light.items()}))
    FIXTURES.write_text(json.dumps(fx))
    j = rng.choice(g.pick(TEST, SHARP), 600, replace=False)
    with torch.no_grad():
        p = torch.from_numpy(np.asarray(g.pictures[np.sort(j)])).float() / 255
        for k in KINDS:
            print(k, "AUC full", round(auc(nets[k](p).numpy(), g.spiral[np.sort(j)]), 4), "rounded", round(auc(light[k](p).numpy(), g.spiral[np.sort(j)]), 4))
    print("site data:", {p.name: p.stat().st_size // 1024 for p in OUT.iterdir()}, "KB")


if __name__ == "__main__":
    main()

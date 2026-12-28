"""Two networks that differ only in what they are shown.

  python -m spirals.train plain      # every picture with the volunteers' answer as it is: the usual way
  python -m spirals.train hardened   # starts from `plain`; sharp galaxies moved away, answers kept from the sharp picture
"""
import copy, json, sys, time

import numpy as np
import torch
from torch.nn import functional as F

from .config import ARTIFACTS, FAIR, MIN_SHARP, SEED, SHARP
from .data import CALIBRATE, TRAIN, Galaxies
from .far import move
from .net import SpiralNet

BATCH, DIM = 256, 6.0


def device():
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def shuffle_look(x, rng):
    """Rotations, mirror, a few pixels of shift, brightness: none of them changes the answer."""
    x = torch.rot90(x, int(rng.integers(4)), (1, 2))
    if rng.random() < 0.5:
        x = x.flip(2)
    x = torch.roll(x, tuple(int(v) for v in rng.integers(-4, 5, 2)), (1, 2))
    return x * torch.tensor(rng.uniform(0.8, 1.25, len(x)), dtype=x.dtype, device=x.device)[:, None, None]


def auc(score, truth):
    """Chance that a spiral scores above a non-spiral."""
    r = np.empty(len(score)); r[np.argsort(score, kind="stable")] = np.arange(1, len(score) + 1)
    n = truth.sum()
    return float((r[truth].sum() - n * (n + 1) / 2) / (n * (len(truth) - n)))


@torch.no_grad()
def predict(net, x, batch=512):
    net.eval()
    return torch.cat([net(x[i:i + batch]) for i in range(0, len(x), batch)]).cpu().numpy()


def train(kind, epochs):
    torch.manual_seed(SEED); rng, dev, g = np.random.default_rng(SEED), device(), Galaxies()
    hard = kind == "hardened"
    idx = g.pick(TRAIN, FAIR if hard else 0)
    x, y, q = (torch.from_numpy(np.asarray(v[idx])).to(dev) for v in (g.pictures, g.label, g.sharp))
    c = g.pick(CALIBRATE, SHARP)
    vx, vq, vy = torch.from_numpy(np.asarray(g.pictures[c])).to(dev).float() / 255, torch.from_numpy(g.sharp[c]).to(dev), g.spiral[c]
    torch.manual_seed(1)
    views = {"as is": vx} | {f"sharpness {t}": move(vx, vq, torch.full_like(vq, t), torch.ones_like(vq)) for t in (4.0, 2.5)}
    net = SpiralNet().to(dev)
    if hard:
        net.load_state_dict(torch.load(ARTIFACTS / "plain.pt", weights_only=True))
    ema = copy.deepcopy(net)
    steps = epochs * (50_000 // BATCH)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1.5e-3 if hard else 3e-3, total_steps=steps, pct_start=0.2)
    log, t0, seen = [], time.time(), 0.0
    for step in range(steps):
        j = torch.from_numpy(rng.integers(0, len(idx), BATCH)).to(dev)
        b, t = x[j].float() / 255, y[j]
        if hard:
            u = torch.from_numpy(rng.random((3, BATCH)).astype(np.float32)).to(dev)
            far = torch.exp(torch.log(q[j]) + u[0] * (np.log(MIN_SHARP) - torch.log(q[j])))
            far = torch.where(u[1] < 0.2, q[j], far)                       # every fifth stays where it is
            b = move(b, q[j], far, torch.exp(u[2] * np.log(DIM)))
        net.train()
        loss = F.binary_cross_entropy_with_logits(net(shuffle_look(b, rng)), t)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
        with torch.no_grad():
            k = min(0.995, (step + 1) / (step + 10))
            for a, v in zip(ema.state_dict().values(), net.state_dict().values()):
                a.copy_(a * k + v * (1 - k)) if a.dtype.is_floating_point else a.copy_(v)
        seen += loss.detach()
        if (step + 1) % (50_000 // BATCH) == 0:
            row = dict(epoch=(step + 1) // (50_000 // BATCH), loss=round(float(seen) / (50_000 // BATCH), 4),
                       **{k: round(auc(predict(ema, v), vy), 4) for k, v in views.items()})
            log.append(row); seen = 0.0
            print(row, f"{time.time() - t0:.0f}s", flush=True)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.cpu() for k, v in ema.state_dict().items()}, ARTIFACTS / f"{kind}.pt")
    (ARTIFACTS / f"train_{kind}.json").write_text(json.dumps(dict(pictures=len(idx), parameters=sum(p.numel() for p in net.parameters()), log=log), indent=1))


if __name__ == "__main__":
    train(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 14)

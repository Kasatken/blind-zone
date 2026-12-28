"""Learning without answers: hide pieces of real light curves and let the network guess them from what is around.

  python -m blindspot.pretrain FOLD [STEPS]     # then: python -m blindspot.train FOLD

Uses the quiet stars of the training folds and, when they are there, the curves collected for the third stage. The held-out
fold and all 454 test objects stay out.
"""
import json, sys, time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .config import ARTIFACTS, CACHE, SEED
from .evaluate import blank
from .model import TransitNet
from .synth import Stars, make_batch
from .train import device, weights


def curves(fold):
    """Network inputs of every curve that may be used: (n, 3, time)."""
    stars = Stars()
    idx = stars.quiet[stars.fold[stars.quiet] != fold]
    feats = [blank(stars, idx)[0]]
    chosen = CACHE / "shape_stars.json"
    if chosen.exists():
        seen, more = {int(t) for t in stars.tic}, []
        for q in json.loads(chosen.read_text()):
            for s in q["sectors"] if not q["test"] and q["tic"] not in seen else ():
                p = CACHE / "curves" / f"{q['tic']}_s{s:04d}.npz"
                if p.exists():
                    more.append(np.load(p)["flux"])
        x = np.stack(more); feats.append(make_batch(x, np.zeros((len(x), 9)), np.zeros(len(x), bool))[0])
    x = np.concatenate(feats)
    return x[x[:, 1].mean(1) > 0.5]


def hide(rng, x, share=0.15):
    """Cut random pieces of 2 to 14 cadences out: (what is left, where it was cut)."""
    b, _, n = x.shape
    gone = np.zeros((b, n), bool)
    for i in range(b):
        while gone[i].mean() < share:
            a = rng.integers(0, n - 14); gone[i, a:a + rng.integers(2, 15)] = True
    left = x.copy(); left[np.broadcast_to(gone[:, None], x.shape)] = 0
    return left, gone & (x[:, 1] > 0)


def pretrain(fold, steps=1500, batch=64):
    rng = np.random.default_rng(SEED + 40 + fold); torch.manual_seed(SEED + 40 + fold)
    x, dev = curves(fold), device()
    held, x = x[:64], x[64:]
    net = TransitNet().to(dev); net.guess = nn.Conv1d(40, 1, 1).to(dev)
    look = lambda v: net.guess(torch.relu(net.blocks(torch.relu(net.stem(v)))))[:, 0]
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps, pct_start=0.1)
    hv, hm = (torch.from_numpy(v).to(dev) for v in hide(np.random.default_rng(1), held)); ht = torch.from_numpy(held[:, 0]).to(dev)
    t0, log = time.time(), []
    for step in range(1, steps + 1):
        b = x[rng.integers(0, len(x), batch)]
        if rng.random() < 0.5:
            b = b[:, :, ::-1].copy()
        left, gone = (torch.from_numpy(v).to(dev) for v in hide(rng, b))
        loss = F.smooth_l1_loss(look(left)[gone], torch.from_numpy(b[:, 0]).to(dev)[gone], beta=0.5)
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
        if step % 250 == 0:
            net.eval()
            with torch.no_grad():
                e, z = (F.smooth_l1_loss(v[hm], ht[hm], beta=0.5).item() for v in (look(hv), torch.zeros_like(ht)))
            net.train(); log.append((step, e, z))
            print(f"fold {fold} step {step}: error {e:.4f}, always guessing zero {z:.4f}  {time.time() - t0:.0f}s", flush=True)
    del net.guess
    out = weights(fold, "pretrained"); out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.cpu() for k, v in net.state_dict().items()}, out)
    out.with_suffix(".json").write_text(json.dumps(dict(curves=len(x), history=log)))


if __name__ == "__main__":
    pretrain(int(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 1500)

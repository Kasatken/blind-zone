"""python -m blindspot.train FOLD [STEPS]   train on the other folds, hold FOLD out"""
import copy, json, sys, time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F

from .config import ARTIFACTS, SEED
from .model import TransitNet
from .prep import detrend
from .synth import FOLDS, Stars, draw_planet, make_batch


def device():
    return "mps" if torch.backends.mps.is_available() else "cpu"


def sigmas(stars, idx):
    return {int(i): detrend(stars.flux[i])[2] for i in idx}


def draw_batch(rng, stars, idx, sig, size, augment=False):
    pick = rng.choice(idx, size)
    params = np.zeros((size, 9))
    for j in range(size // 2):
        params[j] = draw_planet(rng, stars, pick[j], sig[int(pick[j])])
    flux = stars.flux[pick]
    if augment:                      # extra white noise and short dropouts: do not memorise stars
        extra = np.array([sig[int(i)] for i in pick]) * rng.uniform(0, 0.8, size) * (rng.random(size) < 0.5)
        flux = flux + (extra[:, None] * rng.standard_normal(flux.shape)).astype(np.float32)
        for j in np.flatnonzero(rng.random(size) < 0.3):
            a = rng.integers(0, flux.shape[1] - 60)
            flux[j, a:a + rng.integers(5, 60)] = np.nan
    feats, label, _ = make_batch(flux, params, rng.random(size) < 0.5)
    return feats, label, (params[:, 1] > 0).astype(np.float32)


def auc(score, y):
    r = np.argsort(np.argsort(score)) + 1
    p, n = y.sum(), (1 - y).sum()
    return float((r[y == 1].sum() - p * (p + 1) / 2) / (p * n))


def train(fold, steps=1920, batch=64, pool=16):
    rng = np.random.default_rng(SEED + fold); torch.manual_seed(SEED + fold)
    stars, dev = Stars(), device()
    idx = rng.permutation(stars.quiet[stars.fold[stars.quiet] != fold])
    val_idx, tr_idx = idx[:120], idx[120:]          # validation stars also come from the training folds
    sig = sigmas(stars, idx)
    vx, vl, vy = draw_batch(np.random.default_rng(7), stars, val_idx, sig, 1024)
    net = TransitNet().to(dev)
    ema = copy.deepcopy(net).eval()                 # averaged weights: steadier than any single step
    opt = torch.optim.AdamW(net.parameters(), 1.5e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1.5e-3, total_steps=steps, pct_start=0.1)
    best, hist, t0, step = (0.0, None), [], time.time(), 0

    def evaluate():
        with torch.no_grad():
            s = np.concatenate([ema(torch.from_numpy(vx[i:i + 256]).to(dev))[1].cpu().numpy() for i in range(0, len(vx), 256)])
        return auc(s, vy)

    loader = ThreadPoolExecutor(1)                   # next pool is prepared while the GPU trains
    make = lambda: draw_batch(rng, stars, tr_idx, sig, batch * pool, augment=True)
    ahead = loader.submit(make)
    while step < steps:
        feats, label, y = ahead.result()
        ahead = loader.submit(make)
        order = torch.randperm(len(y)).numpy()
        for a in range(0, len(y), batch):
            j = order[a:a + batch]
            x, l, t = (torch.from_numpy(v[j]).to(dev) for v in (feats, label, y))
            cad, star = net(x)
            w = x[:, 1] * (1 + 4 * l)
            loss = F.binary_cross_entropy_with_logits(star, t) + \
                2 * (F.binary_cross_entropy_with_logits(cad, l, reduction="none") * w).sum() / w.sum()
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step(); sched.step(); step += 1
            with torch.no_grad():
                keep = min(0.99, step / (step + 10))
                for e, v in zip(ema.state_dict().values(), net.state_dict().values()):
                    if v.is_floating_point():
                        e.mul_(keep).add_(v, alpha=1 - keep)
            if step >= steps:
                break
        if step % 160 and step < steps:
            continue
        a = evaluate(); hist.append((step, float(loss.item()), a))
        if a > best[0]:
            best = (a, {k: v.cpu().clone() for k, v in ema.state_dict().items()})
        print(f"fold {fold} step {step} loss {loss.item():.3f} val AUC {a:.4f} {time.time() - t0:.0f}s", flush=True)
    ARTIFACTS.mkdir(exist_ok=True)
    torch.save(best[1], ARTIFACTS / f"net_fold{fold}.pt")
    (ARTIFACTS / f"train_fold{fold}.json").write_text(json.dumps(
        dict(fold=fold, steps=steps, train_stars=len(tr_idx), val_stars=len(val_idx), best_val_auc=best[0], history=hist)))
    return best[0]


if __name__ == "__main__":
    train(int(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 1920)

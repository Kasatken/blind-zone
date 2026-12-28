"""Move a galaxy away: the same telescope, a smaller and noisier picture. Mirrored in web/spirals/science.js.

Pictures are always scaled to the galaxy, so distance shows up as blur and coarse grain. A galaxy with sharpness q0
(radius in star widths) seen `k` times farther has sharpness q0 / k.
"""
import numpy as np
import torch

from .config import CROP, NOISE, R90, SIDE, STAR

UNIT = R90 * SIDE / CROP                 # galaxy radius in network pixels
SIGMA = 2 * (2 * np.log(2)) ** 0.5       # FWHM / sigma of a Gaussian


def rows(sigma, n=SIDE):
    """Gaussian blur as a matrix per picture, (batch, n, n); rows sum to one, so edges do not darken."""
    d = torch.arange(n, device=sigma.device, dtype=sigma.dtype)
    k = torch.exp(-0.5 * ((d[None, :, None] - d[None, None]) / sigma.clamp(min=1e-3)[:, None, None]) ** 2)
    return k / k.sum(2, keepdim=True)


def star_sigma(sharp):
    """Blur of the telescope for a picture of this sharpness, network pixels."""
    return UNIT / sharp / SIGMA


def grain_sigma(sharp):
    """Blur that turns white noise into sky noise of the right coarseness."""
    half = UNIT / sharp / STAR           # correlation half-width, network pixels
    return half / (2 * np.log(2) ** 0.5)


def move(x, sharp, target, dim=None, white=None):
    """x: (batch, n, n) in 0..1 with sharpness `sharp`; returns it at sharpness `target` with sky noise times `dim`."""
    add = (star_sigma(target) ** 2 - star_sigma(sharp) ** 2).clamp(min=0) ** 0.5
    K = rows(add)
    y = K @ x @ K.transpose(1, 2)
    if dim is not None:
        G = rows(grain_sigma(target))
        G = G / (G ** 2).sum(2, keepdim=True) ** 0.5                       # unit variance after the blur
        white = torch.randn_like(x) if white is None else white
        # the blur already removed most of the old grain; what is left counts towards the new one
        left = (rows((add ** 2 + grain_sigma(sharp) ** 2) ** 0.5) ** 2).sum(2).mean(1) / (rows(grain_sigma(sharp)) ** 2).sum(2).mean(1)
        amp = NOISE * (dim ** 2 - left ** 2).clamp(min=0) ** 0.5
        y = y + amp[:, None, None] * (G @ white @ G.transpose(1, 2))
    return y.clamp(0, 1)

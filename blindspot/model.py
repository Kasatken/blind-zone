"""A small dilated 1D CNN: for every cadence, the probability that it is inside a transit."""
import torch
from torch import nn


class Block(nn.Module):
    def __init__(self, ch, k, dil):
        super().__init__()
        self.a = nn.Conv1d(ch, ch, k, padding=dil * (k // 2), dilation=dil, bias=False)
        self.na = nn.BatchNorm1d(ch)
        self.b = nn.Conv1d(ch, ch, 1, bias=False)
        self.nb = nn.BatchNorm1d(ch)

    def forward(self, x):
        return x + self.nb(self.b(torch.relu(self.na(self.a(x)))))


class TransitNet(nn.Module):
    """Input (batch, 3, time) -> per-cadence logits (batch, time) and a star-level logit (batch,)."""

    def __init__(self, ch=40, k=5, dilations=(1, 2, 4, 8, 16, 32, 64, 4, 1)):
        super().__init__()
        self.stem = nn.Conv1d(3, ch, 7, padding=3)
        self.blocks = nn.Sequential(*[Block(ch, k, d) for d in dilations])
        self.head = nn.Conv1d(ch, 2, 1)          # cadence logit, star evidence

    def forward(self, x):
        h = self.head(torch.relu(self.blocks(torch.relu(self.stem(x)))))
        mask = x[:, 1]
        cad = h[:, 0]
        ev = torch.where(mask > 0, h[:, 1], torch.full_like(h[:, 1], -30.0))
        star = torch.logsumexp(ev, 1) - 3.0
        return cad, star

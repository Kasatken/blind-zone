"""A small residual network: one grey picture in, one number out (logit of "volunteers would see spiral arms")."""
import torch
from torch import nn

WIDTHS = (16, 32, 64, 96)


def conv(a, b, k=3, stride=1):
    return nn.Sequential(nn.Conv2d(a, b, k, stride, k // 2, bias=False), nn.BatchNorm2d(b))


class Block(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.a, self.b = conv(n, n), conv(n, n)

    def forward(self, x):
        return torch.relu(x + self.b(torch.relu(self.a(x))))


class SpiralNet(nn.Module):
    def __init__(self, drop=0.2):
        super().__init__()
        w, body = WIDTHS, []
        body += [conv(1, w[0], 5, 2), nn.ReLU()]
        for a, b in zip(w[:-1], w[1:]):
            body += [conv(a, b, 3, 2), nn.ReLU(), Block(b)]
        self.body, self.drop, self.head = nn.Sequential(*body), nn.Dropout(drop), nn.Linear(w[-1], 1)

    def forward(self, x):
        """x: (batch, 128, 128) in 0..1."""
        return self.head(self.drop(self.body(4 * x[:, None] - 0.5).mean((2, 3))))[:, 0]

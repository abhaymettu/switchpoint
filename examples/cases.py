"""Independent deterministic examples. No datasets, downloads or hidden fixtures."""

import torch
from torch import nn


def pick(y):
    return y.argmax(dim=-1)


def identity(y):
    return y


class Endpoint(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Linear(2, 2, bias=False)
        self.head = nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            self.features.weight.copy_(torch.eye(2))
            self.head.weight.copy_(torch.tensor([[1.0, 0.0], [1.001, 1.0]]))

    def forward(self, x):
        return self.head(self.features(x))


class Routed(nn.Module):
    """One rounded sign controls a large decision. The body contributes to its magnitude."""

    def __init__(self, width=16):
        super().__init__()
        self.stem = nn.Linear(width, width, bias=False)
        self.router = nn.Linear(1, 1, bias=False)
        self.body = nn.Sequential(
            nn.Linear(width, width), nn.ReLU(), nn.Linear(width, width)
        )
        self.head = nn.Linear(1, 2, bias=False)
        with torch.no_grad():
            self.router.weight.fill_(1.0)
            self.head.weight.copy_(torch.tensor([[-1.0], [1.0]]))

    def forward(self, x, features):
        h = self.stem(features)
        z = self.router(x)
        distance = z - 1.0
        route = distance > 0
        scale = self.body(h).abs().mean(dim=-1, keepdim=True) + 16.0
        return self.head(torch.where(route, scale, -scale))


def parity(x):
    """Promotion at one, two, or three residuals alternates the decision."""
    a = (x[:, 0] - 1.0) > 0
    b = (x[:, 1] - 1.0) > 0
    c = (x[:, 2] - 1.0) > 0
    return a ^ b ^ c


def saturated(x):
    """Zero local derivative in two opposite basins."""
    # Leave the rounded value strictly inside the lower flat region.
    z = torch.relu((x - 1.0) - 2.0**-12)
    score = 16.0 * (2.0 * torch.clamp(z * 2048.0, max=1.0) - 1.0)
    return torch.cat((-score, score), dim=-1)


def source_band(x):
    """For Routed only. A +1 identity router rounds the open-closed band down to one."""
    return (~((x > 1.0) & (x <= 1.0 + 2.0**-8))).float()

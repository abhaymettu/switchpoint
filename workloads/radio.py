"""A matched-filter bank for a synchronous Walsh-code uplink."""

import torch
from torch import nn


def receiver(n, seed):
    codes = torch.ones(1, 1)
    for _ in range(5):
        row = torch.cat([codes, codes], dim=1)
        other = torch.cat([codes, -codes], dim=1)
        codes = torch.cat([row, other])
    rng = torch.Generator().manual_seed(seed)
    bits = torch.randint(2, (n, 8, 32), generator=rng)
    gains = torch.rand(n, 1, 32, generator=rng) * 512
    gains[:, :, 1] = 1.0
    chips = ((bits * 2 - 1) * gains) @ codes
    chips += 0.01 * torch.randn(chips.shape, generator=rng)
    model = nn.Sequential()
    model.add_module("head", nn.Linear(32, 32, bias=False))
    model.head.weight = nn.Parameter(codes / 32, requires_grad=False)
    return model, chips, bits[:, :, 1]


def decode(scores):
    return (scores[:, :, 1] > 0).long()

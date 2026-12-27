"""Public, deterministic symbol translation and associative recall stress tests.

All input features, labels and fitted weights come from local seeded generators.
One decision is one token for G1 and one independent memory/query pair for G2.
The challenge mixture deliberately includes close competitors. It does not
estimate the frequency of such requests in a deployed model.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


def _orthogonal(rows, width):
    return torch.linalg.qr(torch.randn(width, rows), mode="reduced").Q.T.contiguous()


def _linear(weight):
    layer = nn.Linear(weight.shape[1], weight.shape[0], bias=False)
    layer.weight.copy_(weight)
    return layer


def _fit_mlp(x, y, hidden):
    """Random-feature GELU network with a ridge fit on the training dictionary."""
    d = x.size(-1)
    up = nn.Linear(d, hidden, bias=False)
    features = F.gelu(up(x))
    gram = features @ features.T
    gram.diagonal().add_(0.01)
    # Solve in the small dictionary space rather than in hidden dimensions.
    down = nn.Linear(hidden, y.size(-1), bias=False)
    down.weight.mul_(0.1)
    correction = torch.linalg.solve(gram, y - down(features)).T @ features
    down.weight.add_(correction)
    return nn.Sequential(up, nn.GELU(), down)


class Experts(nn.Module):
    """Top-1 dispatch with no capacity loss and no evaluations of idle experts."""

    def __init__(self, experts):
        super().__init__()
        self.bank = nn.ModuleList(experts)

    def forward(self, x, ids):
        order = ids.argsort()
        # The one device-to-host count read is part of the measured forward.
        sizes = F.one_hot(ids, len(self.bank)).sum(0).tolist()
        groups = x.index_select(0, order).split(sizes)
        y = torch.cat(
            [net(chunk) for net, chunk in zip(self.bank, groups) if len(chunk)]
        )
        return y.index_select(0, order.argsort())


class Translation(nn.Module):
    """Each domain has its own bijective dictionary for the same input symbols."""

    def __init__(self, d, hidden, symbols=16, domains=8):
        super().__init__()
        rank = d // 16
        codes = _orthogonal(rank + symbols, d)
        self.register_buffer("symbols", codes[rank:] * math.sqrt(d))
        self.proj = _linear(codes[:rank])
        self.router = _linear(_orthogonal(domains, rank))
        outputs = _orthogonal(symbols, d)
        # A Latin square guarantees that any two domains translate a symbol
        # differently. Neither the expert index nor the answer enters the head.
        table = (torch.arange(symbols)[None] + torch.arange(domains)[:, None]) % symbols
        self.register_buffer("table", table)
        self.experts = Experts(
            [
                _fit_mlp(self.symbols, outputs[row] * math.sqrt(d), hidden)
                for row in table
            ]
        )
        self.head = _linear(outputs)

    def prepare(self, x):
        return F.rms_norm(x, (x.size(-1),))

    def forward(self, x):
        x = self.prepare(x)
        route = self.router(self.proj(x)).argmax(-1)
        return self.head(self.experts(x, route))

    def sample(self, n, seed, hard=0.10):
        g = torch.Generator().manual_seed(seed)
        domains, symbols = self.table.shape
        label = torch.randint(domains, (n,), generator=g)
        other = (label + torch.randint(1, domains, (n,), generator=g)) % domains
        word = torch.randint(symbols, (n,), generator=g)
        scores = torch.randn(n, domains, generator=g).clamp(-2, 2) * 0.15
        difficult = torch.rand(n, generator=g) < hard
        gap = torch.where(difficult, 0.0005 + torch.rand(n, generator=g) * 0.004, 0.5)
        peak = 1.0 + 0.5 * torch.rand(n, generator=g)
        scores[torch.arange(n), label] = peak
        scores[torch.arange(n), other] = peak - gap
        # Realize the desired domain mixture in a noisy continuous embedding.
        # The label comes from the generative process, not a model invocation.
        basis = self.router.weight @ self.proj.weight
        x = self.symbols[word] + 0.20 * torch.randn(n, basis.size(1), generator=g)
        x = x + (scores - x @ basis.T) @ basis
        return (x,), self.table[label, word], label


class Block(nn.Module):
    """Pre-norm self-attention and a residual, dictionary-trained feed-forward layer."""

    def __init__(self, source, target, hidden):
        super().__init__()
        d = source.size(1)
        self.heads = d // 64
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        # Fit individual codes and superpositions, so a soft read can pass
        # through several changes of basis before decoding.
        i, j = torch.triu_indices(len(source), len(source))
        x = (source[i] + source[j]) / 2
        y = (target[i] + target[j]) / 2
        self.ffn = _fit_mlp(F.layer_norm(x, (d,)), y - x, hidden)

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = (
            self.qkv(F.layer_norm(x, (d,)))
            .view(b, t, 3, self.heads, 64)
            .permute(2, 0, 3, 1, 4)
        )
        scores = (q @ k.transpose(-2, -1)) / 8
        values = scores.float().softmax(-1) @ v
        x = x + 0.10 * self.out(values.transpose(1, 2).reshape(b, t, d))
        return x + self.ffn(F.layer_norm(x, (d,)))


class Read(nn.Module):
    """Single cross-attention query, one shared metric and contextual values."""

    def forward(self, addresses, values):
        q, k = addresses[:, :1], addresses[:, 1:]
        scores = (q @ k.transpose(-1, -2)).squeeze(1) * (8 / math.sqrt(k.size(-1)))
        result = scores.float().softmax(-1).unsqueeze(1) @ values
        return result, scores


class Recall(nn.Module):
    """Retrieve a payload by its latent cosine similarity in a noisy key space."""

    def __init__(self, d, hidden, symbols=16):
        super().__init__()
        codes = [_orthogonal(symbols, d) * math.sqrt(d) for _ in range(7)]
        self.register_buffer("symbols", codes[0])
        # Different sensor gains distort the address coordinates. A dense
        # whitening map undoes those gains before the read at depth three.
        basis = _orthogonal(d, d)
        gains = torch.linspace(0.5, 1.5, d)
        self.register_buffer("sensor", basis * gains)
        self.metric = _linear(basis / gains)
        self.read = Read()
        for i in range(6):
            self.add_module(f"block{i}", Block(codes[i], codes[i + 1], hidden))
        self.head = _linear(codes[-1] / math.sqrt(d))

    def prepare(self, x):
        return self.block2(self.block1(self.block0(x)))

    def finish(self, values, retrieved):
        x = torch.cat((retrieved.float(), values), 1)
        x = self.block5(self.block4(self.block3(x)))
        return x[:, 0]

    def forward(self, x, addresses):
        values = self.prepare(x)
        retrieved, _ = self.read(self.metric(addresses), values)
        return self.head(self.finish(values, retrieved))

    def sample(self, n, seed, seq_len=4, hard=0.16):
        if seq_len < 2:
            raise ValueError("need at least two memory slots")
        g = torch.Generator().manual_seed(seed)
        symbols, d = self.symbols.shape
        # The query and its two close keys are sampled on the unit sphere.
        z = torch.randn(n, seq_len + 1, d, generator=g)
        q = F.normalize(z[:, :1], dim=-1)
        v = z[:, 1:]
        v = F.normalize(v - (v * q).sum(-1, keepdim=True) * q, dim=-1)
        idx = torch.rand(n, seq_len, generator=g).argsort(1)
        a, b = idx[:, 0], idx[:, 1]
        rows = torch.arange(n)
        cos = torch.rand(n, seq_len, generator=g) * 0.5 - 0.25
        cos[rows, a] = 0.75 + 0.1 * torch.rand(n, generator=g)
        hard_row = torch.rand(n, generator=g) < hard
        gap = torch.where(hard_row, 0.0006 + 0.0010 * torch.rand(n, generator=g), 0.1)
        cos[rows, b] = cos[rows, a] - gap
        c = cos.unsqueeze(-1)
        keys = c * q + (1 - c.square()).sqrt() * v
        addresses = (torch.cat((q, keys), 1) * math.sqrt(d)) @ self.sensor
        words = torch.randint(symbols, (n, seq_len), generator=g)
        answer = words[rows, a]
        words[rows, b] = (
            answer + torch.randint(1, symbols, (n,), generator=g)
        ) % symbols
        x = self.symbols[words] + 0.025 * torch.randn(n, seq_len, d, generator=g)
        return (x, addresses), answer, a


@torch.no_grad()
def build(name, d=1024, hidden=4096):
    """Return an inference model. The smaller widths are for unit tests only."""
    if d < 128 or d % 64:
        raise ValueError("width must be a multiple of 64 and at least 128")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(3719)
        model = {"G1": Translation, "G2": Recall}[name](d, hidden)
    return model.eval().requires_grad_(False)

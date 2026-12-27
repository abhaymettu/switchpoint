"""Synthetic eager coverage probes. All parameters and inputs are generated locally."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


class ResidualCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(3, 8, 3, padding=1)
        self.act = nn.Hardswish(inplace=True)
        self.mix = nn.Conv2d(8, 8, 3, padding=1)
        self.relu = nn.ReLU(inplace=True)
        self.head = nn.Linear(8, 19)

    def forward(self, x):
        skip = self.act(self.stem(x))
        x = self.mix(skip)
        x += skip
        self.relu(x)  # Deliberately consume the alias, not the return value.
        return self.head(x.mean((2, 3)))


@dataclass
class ModelOutput:
    logits: torch.Tensor
    hidden_states: tuple
    padding: bool


class TokenModel(nn.Module):
    def __init__(self, causal):
        super().__init__()
        self.causal = causal
        self.tokens = nn.Embedding(47, 16)
        self.positions = nn.Embedding(32, 16)
        self.qkv = nn.Linear(16, 48)
        self.shared = nn.Linear(16, 16)
        self.again = self.shared
        self.norm = nn.LayerNorm(16)
        if not causal:
            self.head = nn.Linear(16, 11)

    def forward(self, input_ids, *, attention_mask, position_ids):
        n = input_ids.shape[1]
        if self.causal and n > 7:
            input_ids = input_ids[:, -7:]
            position_ids = position_ids[:, -7:]
            attention_mask = attention_mask[:, -7:]
        x = self.tokens(input_ids) + self.positions(position_ids)
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        padding = not bool(attention_mask.all())
        allowed = attention_mask[:, None, :] if padding else None
        if self.causal:
            size = x.shape[1]
            lower = torch.ones(size, size, dtype=torch.bool, device=x.device).tril()
            allowed = lower if allowed is None else lower & allowed
        context = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed)
        h = self.norm(x + self.shared(context))
        y = self.norm(h + self.again(input=F.gelu(h)))
        if self.causal:
            # A tied functional projection. No output module exists to hook.
            logits = F.linear(y, self.tokens.weight)
        else:
            logits = self.head(y[:, 0])
        return ModelOutput(logits, (h, y), padding)


def decide(output):
    if isinstance(output, torch.Tensor):
        return output.argmax(-1)
    scores = output.logits
    return (scores[:, -1] if scores.ndim == 3 else scores).argmax(-1)


def model_for(name):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(217)
        return (ResidualCNN() if name == "cnn" else TokenModel(name == "lm")).eval()


def inputs(name, seed, count, length=9, padding=True):
    rng = torch.Generator().manual_seed(seed)
    if name == "cnn":
        return (torch.randn(count, 3, length, length, generator=rng),), {}
    tokens = torch.randint(47, (count, length), generator=rng)
    mask = torch.ones_like(tokens, dtype=torch.bool)
    if padding:
        mask[::2, -2] = False
    return (tokens,), {
        "attention_mask": mask,
        "position_ids": torch.arange(length)[None],
    }


@torch.no_grad()
def controls(name, model):
    """Keep the first whole clean batch. No calibration on held examples."""
    for seed in range(200, 300):
        args, kw = inputs(name, seed, 32)
        with torch.autocast("cpu", enabled=False):
            ref = decide(model(*args, **kw))
        with torch.autocast("cpu", dtype=torch.bfloat16):
            low = decide(model(*args, **kw))
        if torch.equal(ref, low):
            return seed, (args, kw)
    raise RuntimeError("No clean synthetic control batch")

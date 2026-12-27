"""Sequence reversal, with a small teacher-forced GRU and greedy inference."""

import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

STEPS = 8
CHECKPOINT = Path(__file__).with_name("reversal.json")


def vocabulary():
    # Every possible eight-symbol string occurs exactly once. The first
    # 8192 are reserved for evaluation, including the separate held-out half.
    ids = torch.randperm(4**STEPS, generator=torch.Generator().manual_seed(731))
    return (ids[:, None] // (4 ** torch.arange(STEPS))) % 4


class Reverser(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.GRU(5, 48, batch_first=True)
        self.decoder = nn.GRU(5, 48, batch_first=True)
        self.head = nn.Linear(48, 4)

    def forward(self, symbols):
        _, state = self.encoder(F.one_hot(symbols, 5).float())
        previous = torch.full_like(symbols[:, :1], 4)
        logits = []
        for _ in range(STEPS):
            out, state = self.decoder(F.one_hot(previous, 5).float(), state)
            scores = self.head(out)
            previous = scores.argmax(-1)
            logits.append(scores)
        return torch.cat(logits, dim=1)


def pretrained():
    model = Reverser()
    weights = json.loads(CHECKPOINT.read_text())
    model.load_state_dict({k: torch.tensor(v) for k, v in weights.items()})
    return model


def train(destination):
    torch.set_num_threads(1)
    torch.manual_seed(173)
    model = Reverser()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    train_set = vocabulary()[8192:]
    for _ in range(300):
        x = train_set[torch.randint(len(train_set), (128,))]
        y = x.flip(1)
        _, state = model.encoder(F.one_hot(x, 5).float())
        tokens = torch.cat([torch.full_like(y[:, :1], 4), y[:, :-1]], dim=1)
        out, _ = model.decoder(F.one_hot(tokens, 5).float(), state)
        loss = F.cross_entropy(model.head(out).flatten(0, 1), y.flatten())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    weights = {k: v.tolist() for k, v in model.state_dict().items()}
    destination.write_text(json.dumps(weights) + "\n")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("destination", type=Path)
    train(parser.parse_args().destination)

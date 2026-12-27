"""One-probe inverted file search over synthetic near-duplicate embeddings."""

import torch
from torch import nn
from torch.nn import functional as F


class Rerank(nn.Module):
    def forward(self, query, items):
        return torch.bmm(items, query.unsqueeze(-1)).squeeze(-1)


class Search(nn.Module):
    def __init__(self, projection, centers, index, vectors):
        super().__init__()
        self.encoder = nn.Linear(*reversed(projection.shape), bias=False)
        self.encoder.weight = nn.Parameter(projection, requires_grad=False)
        self.router = nn.Linear(*reversed(centers.shape), bias=False)
        self.router.weight = nn.Parameter(centers, requires_grad=False)
        self.register_buffer("index", index)
        self.register_buffer("vectors", vectors)
        self.head = Rerank()

    def forward(self, features):
        query = F.normalize(self.encoder(features), dim=-1)
        bucket = self.router(query).argmax(-1)
        ids = self.index[bucket]
        scores = self.head(query, self.vectors[ids.clamp_min(0)])
        return scores.masked_fill(ids < 0, -torch.inf), ids


def nearest(output):
    scores, ids = output
    return ids.gather(1, scores.argmax(-1, keepdim=True)).squeeze(1)


def build_index(seed=9831):
    rng = torch.Generator().manual_seed(seed)
    projection = F.normalize(torch.randn(32, 64, generator=rng), dim=1)

    def encode(features):
        return F.normalize(F.linear(features, projection), dim=1)

    # Fit spherical k-means on an independent population, then build a
    # rectangular posting table padded with -1 for batched lookups.
    train = encode(torch.randn(4096, 64, generator=rng))
    centers = train[:128]
    for _ in range(5):
        cluster = (train @ centers.T).argmax(1)
        sums = torch.zeros_like(centers).index_add_(0, cluster, train)
        centers = F.normalize(sums, dim=1)
    gallery = torch.randn(8192, 64, generator=rng)
    vectors = encode(gallery)
    bucket = (vectors @ centers.T).argmax(1)
    lists = [(bucket == i).nonzero().flatten() for i in range(len(centers))]
    index = nn.utils.rnn.pad_sequence(lists, batch_first=True, padding_value=-1)
    return Search(projection, centers, index, vectors), gallery


def queries(gallery, ids, seed):
    originals = gallery[ids]
    noise = torch.randn(originals.shape, generator=torch.Generator().manual_seed(seed))
    return originals + 0.001 * noise

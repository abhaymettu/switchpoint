"""Keep the original BF16 search and replay numerically close decisions."""
import torch
from torch import nn
from torch.nn import functional as F


def _close(scores, tolerance):
    # Cosine scores live on a unit scale. Use an absolute guard band since
    # both competitors can move, including before the dot product.
    if scores.shape[-1] < 2:
        return scores.new_zeros(scores.shape[0], dtype=torch.bool)
    best = scores.topk(2, dim=-1).values.float()
    return best[:, 0] - best[:, 1] <= tolerance


class _GuardedSearch(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.training = model.training

    def forward(self, features):
        device = features.device.type
        model = self.model
        if (
            not torch.is_autocast_enabled(device)
            or torch.get_autocast_dtype(device) != torch.bfloat16
        ):
            return model(features)

        # Keep the router scores until we check the margin. Search.forward
        # otherwise discards them at argmax, before we see the posting list.
        encoded = model.encoder(features)
        query = F.normalize(encoded, dim=-1)
        logits = model.router(query)
        ids = model.index[logits.argmax(-1)]
        scores = model.head(query, model.vectors[ids.clamp_min(0)])
        scores = scores.masked_fill(ids < 0, -torch.inf)

        # With unit-norm projection rows, a very small projection compared
        # with the input signals cancellation. Normalization can amplify this
        # error even when the apparent winner has a substantial lead.
        norm = encoded.float().norm(dim=-1).clamp_min(1e-12)
        amplification = features.float().norm(dim=-1) / norm
        tolerance = torch.finfo(torch.bfloat16).eps * amplification.clamp_min(2)
        uncertain = _close(logits, tolerance) | _close(scores, tolerance)
        rows = uncertain.nonzero().flatten()
        scores = scores.float()
        if rows.numel():
            # Replay from the original input. Keep corrected scores in FP32
            # so a second BF16 rounding cannot reintroduce a tie.
            with torch.autocast(device, enabled=False):
                exact, exact_ids = model(features.index_select(0, rows).float())
            scores.index_copy_(0, rows, exact)
            ids.index_copy_(0, rows, exact_ids)
        return scores, ids


def apply_repair(model: torch.nn.Module) -> torch.nn.Module:
    """Wrap an FP32 Search for BF16 inference without changing its parameters."""
    return _GuardedSearch(model)

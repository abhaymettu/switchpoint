"""Decision and branch diagnostics. Every score is a search heuristic."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from .graph import tensors


def margin(output):
    """Minimum last-axis top-two gap, or absolute distance to zero for a scalar."""
    if (
        not isinstance(output, torch.Tensor)
        or not output.is_floating_point()
        or not output.numel()
    ):
        raise ValueError(
            "Supply margin_fn for a discrete, empty or structured observation"
        )
    work = output if output.dtype == torch.float64 else output.float()
    if work.ndim and work.shape[-1] >= 2:
        scores = work.topk(2, dim=-1).values
        return (scores[..., 0] - scores[..., 1]).amin()
    return work.abs().amin()


def minimum(value):
    if isinstance(value, torch.Tensor):
        return float(value.amin().item())
    return float(value)


def should_trigger(value, threshold):
    gap = minimum(value)
    return not math.isfinite(gap) or gap <= threshold


@dataclass(frozen=True)
class Difference:
    name: str
    op: str
    max_abs: float
    relative: float
    reference_gap: float | None
    fast_gap: float | None
    winner_flips: int
    sign_flips: int
    discrete_flips: int

    @property
    def score(self):
        """Order actual changes before margin contraction and relative error."""
        collapse = 0.0
        if self.reference_gap is not None and self.reference_gap > 0:
            collapse = max(0.0, 1 - self.fast_gap / self.reference_gap)
        return (
            bool(self.discrete_flips),
            bool(self.winner_flips or self.sign_flips),
            collapse,
            self.relative,
        )


def difference(site, ref, low):
    max_abs, relative = 0.0, 0.0
    winners = signs = discrete = 0
    r_gap = f_gap = None
    for r, f in zip(tensors(ref), tensors(low)):
        if r.shape != f.shape:
            discrete += 1
            continue
        if not r.numel():
            continue
        if not r.is_floating_point():
            discrete += int((r != f).sum())
            continue
        r = r.double() if r.dtype == torch.float64 else r.float()
        f = f.to(r.dtype)
        delta = float((r - f).abs().amax())
        scale = float(r.abs().amax())
        if not math.isfinite(delta):
            delta = math.inf
        max_abs = max(max_abs, delta)
        relative = max(relative, delta / max(1e-30, scale))
        signs += int(((r > 0) != (f > 0)).sum())
        if r.ndim and r.shape[-1] >= 2:
            winners += int((r.argmax(-1) != f.argmax(-1)).sum())
        if r_gap is None:
            r_gap, f_gap = float(margin(r)), float(margin(f))
    return Difference(
        site.name, site.op, max_abs, relative, r_gap, f_gap, winners, signs, discrete
    )


def propagate(parents, evidence):
    """Strongest downstream evidence per site, breaking ties by shortest path.

    Parents are in topological insertion order. Visit each edge once, even
    for shared producers, long chains and many-input reductions.
    """
    priority = {n: (evidence[n], 0) if n in evidence else () for n in parents}
    for name in reversed(parents):
        if not priority[name]:
            continue
        signal, distance = priority[name]
        for parent in parents[name]:
            priority[parent] = max(priority[parent], (signal, distance - 1))
    return priority


def ranking(graph, diagnostics):
    """Prioritize operands of a changed discrete choice over its index/bit."""
    parents = {n: graph.sites[n].parents for n in graph.names if n in graph.ancestors}
    evidence = {}
    for rows in diagnostics:
        for row in rows:
            score = row.score
            if row.name in parents and any(score):
                evidence[row.name] = max(evidence.get(row.name, ()), score)
    priority = propagate(parents, evidence)
    # A rounded operand can change the decision before the discrete operator
    # executes. Keep that operator available for cuts which require it too.
    for name, signal in evidence.items():
        if signal[0] and parents[name]:
            priority[name] = (signal, -len(parents))
    return tuple(sorted(priority, key=priority.get, reverse=True))

"""Reusable graphs and optional speculative recomputation."""

from __future__ import annotations

import math
from dataclasses import dataclass

from torch import nn

from .diagnostics import margin, should_trigger


@dataclass
class Run:
    output: object
    observed: object
    triggered: bool = False


class Gate(nn.Module):
    """Cache the unaffected frontier and rerun only changed sites and descendants."""

    def __init__(self, graph, promoted, *, threshold, monitor=None, margin_fn=None):
        super().__init__()
        if threshold < 0 or math.isnan(threshold):
            raise ValueError("threshold must be nonnegative")
        if monitor is not None and (
            monitor not in graph.nodes or graph.nodes[monitor].op == "output"
        ):
            raise ValueError(f"Unknown monitor {monitor!r}")
        self.threshold = threshold
        self.margin_fn = margin_fn or margin
        self.replay, self.frontier = graph.build(promoted, inspect=True, replay=True)
        self.monitor = monitor
        extra = (monitor,) if monitor else ()
        self.fast = graph.build((), capture=self.frontier + extra, inspect=True)
        affected = graph.affected(promoted)
        self.replayed_sites = tuple(n for n in graph.names if n in affected)
        self.promoted = tuple(promoted)

    def run(self, *args):
        out, observed, saved = self.fast(*args)
        probe = saved[-1] if self.monitor else observed
        fired = should_trigger(self.margin_fn(probe), self.threshold)
        if fired:
            out, observed, _ = self.replay(*saved[: len(self.frontier)])
        return Run(out, observed, fired)

    def forward(self, *args):
        return self.run(*args).output


class Static(nn.Module):
    """No interpreter, hooks, decision function or margin check on the hot path."""

    def __init__(self, graph, promoted):
        super().__init__()
        self.program = graph.build(promoted)
        self.probe = graph.build(promoted, inspect=True) if graph.tap else None
        self.promoted = tuple(promoted)

    def run(self, *args):
        if self.probe is not None:
            out, observed, _ = self.probe(*args)
            return Run(out, observed)
        out = self.program(*args)
        return Run(out, out)

    def forward(self, *args):
        return self.program(*args)

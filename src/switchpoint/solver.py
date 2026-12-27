"""Public search interface for observed decision preservation."""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass

import torch
from torch.utils._pytree import tree_map

from .diagnostics import difference, ranking
from .graph import Graph, UnsupportedGraph, as_args, same, tensors
from .runtime import Gate, Static
from .search import Trial, search

METHODS = (
    "fast",
    "whole_fp32",
    "final_op_promotion",
    "selective_output_recompute",
    "polygraphy_prefix_suffix",
    "ddmin_search",
    "polygraphy_search",
    "switchpoint_targeted",
)


def _snapshot(value):
    return tree_map(
        lambda v: v.detach().clone() if isinstance(v, torch.Tensor) else v, value
    )


def sync(args):
    for device in {t.device for t in tensors(args) if t.is_cuda}:
        torch.cuda.synchronize(device)


def _always(_):
    return 0.0


def _data(value):
    return tree_map(lambda v: v.tolist() if isinstance(v, torch.Tensor) else v, value)


@dataclass
class Case:
    args: tuple
    reference: object
    fast: object
    changed: bool


@dataclass(frozen=True)
class Discovery:
    setup_seconds: float
    setup_forwards: int
    search_seconds: float
    search_forwards: int
    validation_forwards: int
    validation_replays: int
    telemetry_seconds: float
    backwards: int = 0


class Plan:
    """A tested mask and its execution artifact. Call runtime to deploy without the search state."""

    def __init__(
        self, problem, method, runtime, minimality, trials, passed, triggered, cost
    ):
        self.problem = problem
        self.method = method
        self.runtime = runtime
        self.promoted = runtime.promoted
        self.minimality = minimality
        self.trials = trials
        self.passed = passed
        self.triggered = triggered
        self.discovery = cost

    @property
    def program(self):
        """Bare FX GraphModule for a static plan or a two-graph Gate for a dynamic plan."""
        return (
            self.runtime.program if isinstance(self.runtime, Static) else self.runtime
        )

    @property
    def sufficient(self):
        return all(self.passed)

    def __call__(self, *args):
        return self.program(*args)

    def decision(self, *args):
        return self.problem.decision_fn(self.runtime.run(*args).observed)

    def gated(self, threshold, *, monitor=None, margin_fn=None, fallback="targeted"):
        """Make a new runtime policy. The discovery guarantee does not transfer to this policy."""
        if fallback not in {"targeted", "reference"}:
            raise ValueError("fallback must be targeted or reference")
        promoted = self.promoted if fallback == "targeted" else self.problem.graph.names
        if not promoted:
            raise ValueError(
                "Empty repair. Use fallback='reference' to gate the whole graph."
            )
        return Gate(
            self.problem.graph,
            promoted,
            threshold=threshold,
            monitor=monitor,
            margin_fn=margin_fn or self.problem.margin_fn,
        )

    def fit_gate(self, *, fallback="targeted"):
        """Calibrate a single top-two/zero-gap monitor from already collected telemetry.

        Require a trigger on every observed disagreement, then minimize control
        triggers. This empirical rule has no recall guarantee on another input.
        """
        p = self.problem
        if not self.sufficient or not any(c.changed for c in p.cases):
            raise ValueError("Need a successful repair and at least one flip")
        choices = []
        for index, name in enumerate(p.graph.names):
            if name not in p.graph.ancestors or p.graph.kinds[name] != "tensor":
                continue
            gaps = [rows[index].fast_gap for rows in p.diagnostics]
            if any(gap is None for gap in gaps):
                continue
            threshold = max(
                (
                    gap
                    for gap, c in zip(gaps, p.cases)
                    if c.changed and math.isfinite(gap)
                ),
                default=0.0,
            )
            false_triggers = sum(
                not c.changed and (not math.isfinite(gap) or gap <= threshold)
                for gap, c in zip(gaps, p.cases)
            )
            choices.append((false_triggers, p.ranked.index(name), name, threshold))
        if not choices:
            raise ValueError("No floating monitor. Supply an explicit gate.")
        _, _, monitor, threshold = min(choices)
        from .diagnostics import margin

        return self.gated(
            threshold, monitor=monitor, margin_fn=margin, fallback=fallback
        )

    def report(self):
        cases = self.problem.cases
        return {
            "reference_dtype": str(self.problem.graph.reference),
            "fast_dtype": str(self.problem.graph.fast),
            "unconditional_no_margin": getattr(self.runtime, "margin_fn", None)
            is _always,
            "method": self.method,
            "promoted": self.promoted,
            "minimality": self.minimality,
            "sufficient": self.sufficient,
            "passed": self.passed,
            "triggered": self.triggered,
            "recovered": sum(ok and c.changed for ok, c in zip(self.passed, cases)),
            "changed": sum(c.changed for c in cases),
            "preserved": sum(ok and not c.changed for ok, c in zip(self.passed, cases)),
            "controls": sum(not c.changed for c in cases),
            "discovery": asdict(self.discovery),
            "trials": [asdict(t) for t in self.trials],
        }

    def emit_reproducer(self, path, *, index=0, decision_source=None, compact=True):
        """Write a standalone check for one observed flip and this static repair."""
        from .repro import emit

        return emit(
            self, path, index=index, decision_source=decision_source, compact=compact
        )


class Problem:
    """Prepare comparable endpoints and collect site evidence on supplied inputs only."""

    @torch.no_grad()
    def __init__(
        self,
        model,
        example,
        decision_fn,
        *,
        reference_dtype=torch.float32,
        fast_dtype=torch.bfloat16,
        examples=(),
        controls=(),
        tap=None,
        margin_fn=None,
    ):
        args = as_args(example)
        sync(args)
        started = time.perf_counter()
        self.decision_fn = decision_fn
        self.margin_fn = margin_fn
        self.graph = g = Graph(model, args, fast_dtype, reference_dtype, tap)
        ref = g.build(g.names, inspect=True, capture=g.names)
        fast = g.build((), inspect=True, capture=g.names)
        self.cases = []
        self.diagnostics = []
        self.telemetry_seconds = 0.0
        self.has_gap = True
        examples = (example, *examples)
        for i, x in enumerate((*examples, *controls)):
            args = as_args(x)
            r_out, r_tap, r_values = ref(*args)
            f_out, f_tap, f_values = fast(*args)
            if not same(r_out, g.original(args, True)) or not same(
                f_out, g.original(args, False)
            ):
                raise UnsupportedGraph(
                    f"FX and eager endpoints disagree on input {i}. Check explicit dtype casts, "
                    "state, mutation, randomness or captured constants."
                )
            r, f = _snapshot(decision_fn(r_tap)), _snapshot(decision_fn(f_tap))
            changed = not same(r, f)
            if i >= len(examples) and changed:
                raise ValueError(
                    f"Control {i - len(examples)} already flips. Use examples instead."
                )
            self.cases.append(Case(args, r, f, changed))
            self.has_gap &= (
                isinstance(f_tap, torch.Tensor)
                and f_tap.is_floating_point()
                and f_tap.numel() > 0
            )
            sync(args)
            start_telemetry = time.perf_counter()
            self.diagnostics.append(
                tuple(
                    difference(site, rv, fv)
                    for site, rv, fv in zip(g.sites.values(), r_values, f_values)
                )
            )
            self.telemetry_seconds += time.perf_counter() - start_telemetry
        del g.eager
        start_telemetry = time.perf_counter()
        self.ranked = ranking(
            g, [d for d, c in zip(self.diagnostics, self.cases) if c.changed]
        )
        sync(args)
        self.telemetry_seconds += time.perf_counter() - start_telemetry
        self.setup_seconds = time.perf_counter() - started
        self.setup_forwards = 2 + 4 * len(self.cases)

    def compile(self, promoted):
        """Apply named call sites on this frozen snapshot without another search."""
        return self.graph.build(promoted)

    def evidence(self):
        return {
            "sites": [asdict(site) for site in self.graph.sites.values()],
            "ranking": self.ranked,
            "cases": [
                {
                    "reference": _data(c.reference),
                    "fast": _data(c.fast),
                    "changed": c.changed,
                    "differences": [asdict(d) for d in rows],
                }
                for c, rows in zip(self.cases, self.diagnostics)
            ],
        }

    @torch.no_grad()
    def solve(self, method="switchpoint_targeted", *, threshold=0.01, exact_limit=10):
        if method not in METHODS:
            raise ValueError(f"Unknown method {method!r}, expected one of {METHODS}")
        if exact_limit < 1:
            raise ValueError("exact_limit must be positive")
        g = self.graph
        cache = {
            frozenset(): tuple(not c.changed for c in self.cases),
            frozenset(g.names): (True,) * len(self.cases),
        }
        trials = []
        sync(self.cases[0].args)
        started = time.perf_counter()

        def check(mask):
            key = frozenset(mask)
            if key not in cache:
                ordered = tuple(n for n in g.names if n in key)
                candidate = g.build(ordered, inspect=True)
                cache[key] = tuple(
                    same(self.decision_fn(candidate(*c.args)[1]), c.reference)
                    for c in self.cases
                )
                trials.append(Trial(ordered, cache[key]))
            return all(cache[key])

        minimality = "untested"
        if method == "fast":
            mask = ()
        elif method == "whole_fp32":
            mask = g.names
        elif method in ("final_op_promotion", "selective_output_recompute"):
            mask = (g.endpoint,) if g.endpoint else ()
        else:
            mask, minimality = search(g, method, check, self.ranked, exact_limit)
        ordered = tuple(n for n in g.names if n in mask)
        if method == "selective_output_recompute" and ordered:
            runtime = Gate(
                g,
                ordered,
                threshold=threshold,
                margin_fn=self.margin_fn or (None if self.has_gap else _always),
            )
        else:
            runtime = Static(g, ordered)
        sync(self.cases[0].args)
        elapsed = time.perf_counter() - started
        passed, triggered = [], []
        for c in self.cases:
            run = runtime.run(*c.args)
            passed.append(same(self.decision_fn(run.observed), c.reference))
            triggered.append(run.triggered)
        if minimality != "untested" and not all(passed):
            raise RuntimeError(
                "Candidate failed validation. Check determinism and precision assumptions."
            )
        cost = Discovery(
            self.setup_seconds,
            self.setup_forwards,
            elapsed,
            len(trials) * len(self.cases),
            len(self.cases),
            sum(triggered),
            self.telemetry_seconds,
        )
        return Plan(
            self,
            method,
            runtime,
            minimality,
            tuple(trials),
            tuple(passed),
            tuple(triggered),
            cost,
        )


def solve(
    model,
    example,
    decision_fn,
    *,
    method="switchpoint_targeted",
    threshold=0.01,
    exact_limit=10,
    **kwargs,
):
    """Convenience entry point. Use Problem.solve to share preparation across methods."""
    return Problem(model, example, decision_fn, **kwargs).solve(
        method, threshold=threshold, exact_limit=exact_limit
    )

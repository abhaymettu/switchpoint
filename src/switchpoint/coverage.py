"""Native AMP repairs for deterministic eager models, including Python branches.

    from switchpoint.coverage import Call, EagerProblem

    batch = Call((ids,), {"attention_mask": mask, "position_ids": positions})
    problem = EagerProblem(model, batch, lambda o: o.logits[:, -1].argmax(-1))
    plan = problem.solve()
    with torch.no_grad(), problem.amp():
        output = plan(ids, attention_mask=mask, position_ids=positions)
    plan.export_reproducer("flip.py")

The model must be an FP32 eval computation on one device. In-place writes to
intermediates are fine. Do not mutate weights, caches or other persistent state.
Calibration uses private copies of the inputs. Deployment preserves the
model's usual input side effects. Do not rely on aliased input views.
Search and export are offline. Keep plan.program for deployment, under the
same autocast settings. The exported program freezes one observed execution.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from dataclasses import dataclass, field, fields, is_dataclass
from itertools import combinations
from types import MethodType, SimpleNamespace

import torch
from torch import nn
from torch.overrides import TorchFunctionMode
from torch.utils._pytree import tree_flatten, tree_map, tree_unflatten

from .autocast import AutocastProblem, _KERNELS
from .graph import UnsupportedGraph, as_args, same, tensors
from .repro import export_reproducer
from .search import shrink


@dataclass
class Call:
    """One model invocation. A plain mapping is shorthand for keyword inputs."""

    args: tuple = ()
    kwargs: dict = field(default_factory=dict)

    def run(self, program):
        return program(*self.args, **self.kwargs)

    def replay(self, program):
        # Never feed the result of one in-place activation to the next trial.
        return copy.deepcopy(self).run(program)


def _call(inputs):
    if isinstance(inputs, Mapping):
        inputs = Call(kwargs=dict(inputs))
    elif not isinstance(inputs, Call):
        inputs = Call(as_args(inputs))
    # PyTorch refuses to deepcopy tensors with a grad_fn. Keep their values
    # and requires_grad flags, without retaining the preprocessing graph.
    memo = {
        id(x): x.detach().clone().requires_grad_(x.requires_grad)
        for x in tensors((inputs.args, inputs.kwargs))
        if not x.is_leaf
    }
    return copy.deepcopy(inputs, memo)


def _equal(a, b):
    # Unregistered dataclasses can have a tensor-valued __eq__. Some ModelOutput
    # classes are also mappings, with optional fields absent from the mapping.
    if type(a) is not type(b):
        return False
    if is_dataclass(a):
        return all(_equal(getattr(a, f.name), getattr(b, f.name)) for f in fields(a))
    if isinstance(a, Mapping):
        return list(a) == list(b) and all(_equal(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(_equal(x, y) for x, y in zip(a, b))
    return same(a, b)


def _fp32(x):
    if isinstance(x, torch.Tensor) and x.dtype in (torch.bfloat16, torch.float16):
        return x.float()
    return x


def _fused(layer, *args, **kwargs):
    # Dispatch the entire standard module as one operator. Inside its native
    # forward our mode has been popped, so has_torch_function cannot quietly
    # turn off fused attention. No process-wide backend switches or hooks.
    if torch.overrides.has_torch_function((layer,)):
        return torch.overrides.handle_torch_function(
            _fused, (layer,), layer, *args, **kwargs
        )
    return type(layer).forward(layer, *args, **kwargs)


class _Precision(TorchFunctionMode):
    """Intercept the Python op before AMP converts its arguments.

    Group by op and first direct parameter, never by a branch-dependent call
    counter. Parameterless calls of one kind share an intervention.
    """

    def __init__(self, device, owners, promoted=(), seen=None):
        super().__init__()
        self.device, self.owners = device, owners
        self.promoted, self.seen = promoted, seen

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kw = kwargs or {}
        op = getattr(func, "__name__", None)
        if (
            (func is _fused or op in _KERNELS)
            and kw.get("out") is None
            and kw.get("dtype") is None
            and (self.seen is not None or torch.is_autocast_enabled(self.device))
        ):
            if func is _fused:
                key = self.owners[args[0]]
            else:
                key = "@" + op
                for value in (*args, kw.get("weight"), *kw.values()):
                    if isinstance(value, nn.Parameter) and value in self.owners:
                        key += ":" + self.owners[value]
                        break
            if self.seen is not None:
                self.seen[key] = None
            if key in self.promoted:
                with torch.autocast(self.device, enabled=False):
                    args, kw = tree_map(_fp32, (args, kw))
                    return func(*args, **kw)
        return func(*args, **kw)


class _Program(nn.Module):
    def __init__(self, graph, promoted):
        super().__init__()
        self.model, self.device = graph.original, graph.device
        self.owners, self.promoted = graph.owners, promoted
        self.eval()

    def forward(self, *args, **kwargs):
        if not torch.is_autocast_enabled(self.device):
            return self.model(*args, **kwargs)
        with _Precision(self.device, self.owners, self.promoted):
            return self.model(*args, **kwargs)


class EagerGraph:
    """Observed operator groups. The executable is still the original Python model."""

    def __init__(self, model, device):
        self.original = copy.deepcopy(model).eval()
        self.device = device
        self.owners = {p: name for name, p in self.original.named_parameters()}
        for name, layer in self.original.named_modules():
            # Leave custom forwards and subclasses intact.
            if type(layer) in (
                nn.MultiheadAttention,
                nn.TransformerEncoderLayer,
                nn.LSTM,
                nn.GRU,
                nn.RNN,
            ) and "forward" not in vars(layer):
                self.owners[layer] = (
                    f"@{type(layer).__name__.lower()}:{name or '<root>'}"
                )
                layer.forward = MethodType(_fused, layer)
        self._seen = {}

    @property
    def names(self):
        return tuple(self._seen)

    def observe(self, call):
        with _Precision(self.device, self.owners, seen=self._seen):
            return call.run(self.original)

    def compile(self, promoted=()):
        mask = frozenset(promoted)
        unknown = mask.difference(self._seen)
        if unknown:
            raise ValueError(f"Unknown AMP sites {unknown}")
        # No hooks, observer, dispatch mode or wrapper on an empty mask.
        return _Program(self, mask) if mask else self.original


@dataclass
class _Case:
    call: Call
    reference: torch.Tensor
    fast: torch.Tensor
    changed: torch.Tensor


def _wrong(value, reference):
    if (
        not isinstance(value, torch.Tensor)
        or value.shape != reference.shape
        or value.dtype != reference.dtype
        or value.device != reference.device
    ):
        raise UnsupportedGraph("Decision shape, dtype or device changed")
    return (value != reference).reshape(len(reference), -1).any(1)


@dataclass
class EagerPlan:
    problem: EagerProblem
    promoted: tuple
    program: nn.Module
    trials: list
    minimality: str

    def __call__(self, *args, **kwargs):
        return self.program(*args, **kwargs)

    def export_reproducer(self, path):
        """Adapt structured inputs to the shared, tensor-only ATen exporter."""
        p = self.problem
        c = p.cases[0]
        leaves, spec = tree_flatten((c.call.args, c.call.kwargs))

        def batched(x):
            return torch.is_tensor(x) and x.ndim and len(x) == len(c.changed)

        # Save broadcast inputs (e.g. [1, length] position IDs) as constants
        # in the lowered example. Only slice actual batch inputs for reduction.
        flat = tuple(x for x in leaves if batched(x))

        def bind(program):
            def run(*xs):
                it = iter(xs)
                values = [next(it) if batched(v) else v for v in leaves]
                args, kw = tree_unflatten(
                    [v.clone() if torch.is_tensor(v) else v for v in values], spec
                )
                return program(*args, **kw)

            return run

        # Keep the discovery program eager. Lower only the observed example
        # and decision, with identical argument binding for all three passes.
        proxy = SimpleNamespace(
            cases=[SimpleNamespace(args=flat, changed=c.changed)],
            graph=SimpleNamespace(trace=bind(p.graph.original)),
            device=p.device,
            dtype=p.dtype,
            decide=p.decide,
            amp=p.amp,
        )
        return export_reproducer(
            SimpleNamespace(
                problem=proxy, program=bind(self.program), promoted=self.promoted
            ),
            path,
        )


class EagerProblem:
    """Fit an eager intervention to observed flips and *all* original agreements.

    Supply a tensor, positional tuple, kwargs mapping or Call per batch. The
    reference decision sets the row count. Return one discrete decision row
    per example, matching a batch-first input. Masks may have other shapes.
    Repeated shared weights have one site. Ungrouped functional calls without
    weights (e.g. SDPA) share a site by operator across the entire model.
    """

    @torch.no_grad()
    def __init__(
        self,
        model,
        example,
        decision_fn,
        *,
        examples=(),
        controls=(),
        fast_dtype=torch.bfloat16,
    ):
        if fast_dtype not in (torch.bfloat16, torch.float16):
            raise ValueError("Expected BF16 or FP16")
        self.dtype, self.decide = fast_dtype, decision_fn
        self.cases, self.forwards = [], 0
        calibration = (example, *examples)
        for index, inputs in enumerate((*calibration, *controls)):
            call = _call(inputs)
            xs = tensors((call.args, call.kwargs))
            if not xs:
                raise ValueError("Expected a tensor input")
            if not index:
                device = xs[0].device
                self.device = device.type
                with self.amp(False):
                    self.graph = EagerGraph(model, self.device)
                if any(
                    p.is_floating_point() and p.dtype != torch.float32
                    for p in self.graph.original.parameters()
                ):
                    raise ValueError("Expected FP32 weights")
            if any(x.device != device for x in xs):
                raise ValueError("Expected inputs on one device")
            # A flip can route to an entirely different subnetwork. The AMP
            # path alone then hides a necessary site on the correct branch.
            ref = self._observe(call, False)
            fast = self._observe(call, True)
            if (
                not isinstance(ref, torch.Tensor)
                or not ref.ndim
                or not ref.numel()
                or ref.is_floating_point()
                or ref.is_complex()
                or not any(x.ndim and len(x) == len(ref) for x in xs)
            ):
                raise ValueError("Return one discrete tensor decision per row")
            changed = _wrong(fast, ref)
            if index >= len(calibration) and changed.any():
                raise ValueError("Control already differs under autocast")
            self.cases.append(_Case(call, ref, fast, changed))

    def amp(self, enabled=True):
        return torch.autocast(self.device, dtype=self.dtype, enabled=enabled)

    def _observe(self, call, enabled):
        with self.amp(enabled):
            native = call.replay(self.graph.original)
            observed = self.graph.observe(copy.deepcopy(call))
            self.forwards += 2
            if not _equal(native, observed):
                raise UnsupportedGraph("Operator observation changed native output")
            decision = self.decide(native)
            # A broadcast input of length one must not validate a decision
            # accidentally sliced down to one row from a larger output.
            if (
                not enabled
                and torch.is_tensor(native)
                and native.ndim
                and torch.is_tensor(decision)
                and decision.ndim
                and len(decision) != len(native)
            ):
                raise ValueError("Return one discrete tensor decision per row")
            return decision

    @torch.no_grad()
    def solve(self, *, exact_limit=8):
        """Exhaust small graphs. Probe both ends geometrically on large ones."""
        trials = []
        cache = {frozenset(): not any(c.changed.any() for c in self.cases)}

        def check(mask):
            key = frozenset(mask)
            if key not in cache:
                program = self.graph.compile(key)
                misses = regressions = 0
                try:
                    for case in self.cases:
                        with self.amp():
                            self.forwards += 1
                            result = self.decide(case.call.replay(program))
                        wrong = _wrong(result, case.reference)
                        misses += int((wrong & case.changed).sum())
                        regressions += int((wrong & ~case.changed).sum())
                except torch.OutOfMemoryError:
                    raise
                except (RuntimeError, UnsupportedGraph) as exc:
                    # Some mixed-dtype combinations cannot execute. Never
                    # count one as a pass or prune its supersets.
                    if not key:
                        raise
                    trials.append({"mask": sorted(key), "error": str(exc)})
                    cache[key] = False
                    return False
                trials.append(
                    {"mask": sorted(key), "missed": misses, "regressions": regressions}
                )
                cache[key] = misses == regressions == 0
            return cache[key]

        sites = self.graph.names
        small = len(sites) <= exact_limit
        minimality = "minimum-cardinality"
        mask = () if check(()) else None
        if mask is None and small:
            mask = next(
                (
                    m
                    for n in range(1, len(sites) + 1)
                    for m in combinations(reversed(sites), n)
                    if check(m)
                ),
                None,
            )
        elif mask is None:
            # Try the endpoint first. An early pair can work even when a
            # much longer suffix also works or the full mask fails.
            size = 1
            while size < len(sites):
                for candidate in (sites[-size:], sites[:size]):
                    if check(candidate):
                        mask = candidate
                        break
                if mask:
                    break
                size *= 2
            if mask is None and check(sites):
                mask = sites
            if mask is None:
                # Failure isn't monotone. Keep interior singletons reachable.
                mask = next(((s,) for s in sites if check((s,))), None)
            if mask and len(mask) > 1:
                mask, minimality = shrink(mask, check, exact_limit)
        if mask is None:
            scope = "all subsets" if small else "tested singletons and blocks"
            raise UnsupportedGraph(
                f"No eager repair among {scope} of {len(sites)} sites"
            )
        return EagerPlan(self, mask, self.graph.compile(mask), trials, minimality)


def autocast_problem(
    model, example, decision_fn, *, examples=(), controls=(), fast_dtype=torch.bfloat16
):
    """Choose an observed-faithful FX trace or keep the original eager program.

    Each example is a separate request and may contain flips. Explicit controls
    must already agree. Both backends preserve every calibration agreement.
    A failed search on a faithful trace is reported without retrying another
    search. Only FX plans support fit_gate().
    """
    examples, controls = tuple(examples), tuple(controls)
    options = dict(examples=examples, controls=controls, fast_dtype=fast_dtype)
    requests = (example, *examples, *controls)
    discarded = 0
    if any(isinstance(x, (Call, Mapping)) for x in requests):
        reason = "Structured call"
    elif any(getattr(m, "inplace", False) is True for m in model.modules()):
        reason = "In-place module"
    elif any(not all(torch.is_tensor(x) for x in as_args(r)) for r in requests):
        reason = "Non-tensor argument"
    else:
        try:
            return AutocastProblem(model, example, decision_fn, **options)
        except UnsupportedGraph as exc:
            reason = str(exc)
            discarded = getattr(exc, "fx_forwards", 0)
    problem = EagerProblem(model, example, decision_fn, **options)
    problem.fallback_reason = reason
    problem.fx_forwards = discarded
    problem.forwards += discarded
    return problem

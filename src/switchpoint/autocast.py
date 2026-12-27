"""Native autocast inference. Group repeated modules and retain actual branch scores."""

from __future__ import annotations

import copy
import math
import operator
from dataclasses import dataclass, is_dataclass

import torch
from torch import fx, nn
from torch.utils._pytree import tree_map

from .diagnostics import propagate
from .graph import UnsupportedGraph, as_args, op_name, same, tensors
from .search import bisect_ends, ddmin, targeted

# These are intervention points, not a reimplementation of AMP's dispatch table.
_KERNELS = {
    "linear",
    "matmul",
    "mm",
    "bmm",
    "addmm",
    "baddbmm",
    "einsum",
    "conv1d",
    "conv2d",
    "conv3d",
    "scaled_dot_product_attention",
}


def _upcast(value, dtype=torch.float32):
    return tree_map(
        lambda x: (
            x.to(dtype)
            if isinstance(x, torch.Tensor)
            and x.dtype in (torch.bfloat16, torch.float16)
            else x
        ),
        value,
    )


class _Promote(nn.Module):
    def __init__(self, target):
        super().__init__()
        self.target = target
        self.double_weights = isinstance(target, nn.Module) and any(
            p.dtype == torch.float64 for p in target.parameters()
        )

    def forward(self, *args, **kwargs):
        inputs = tensors((args, kwargs))
        double = self.double_weights or any(x.dtype == torch.float64 for x in inputs)
        with torch.autocast(inputs[0].device.type, enabled=False):
            args, kwargs = _upcast(
                (args, kwargs), torch.float64 if double else torch.float32
            )
            if isinstance(self.target, str):
                return getattr(args[0], self.target)(*args[1:], **kwargs)
            return self.target(*args, **kwargs)


def _site(node, root):
    if node.op == "call_module":
        module = root.get_submodule(node.target)
        if (
            isinstance(
                module,
                (
                    nn.RNNBase,
                    nn.RNNCellBase,
                    nn.MultiheadAttention,
                    nn.TransformerEncoderLayer,
                ),
            )
            or op_name(node, root) in _KERNELS
        ):
            return node.target
    if node.op in ("call_function", "call_method") and op_name(node, root) in _KERNELS:
        return "@" + node.name
    return None


_COMPARE = {"lt": operator.lt, "gt": operator.gt, "ge": operator.ge, "le": operator.le}


def _argument(node, index, name, default=None):
    return (
        node.args[index] if len(node.args) > index else node.kwargs.get(name, default)
    )


def _decision(graph, decide):
    output = next(n for n in graph.nodes if n.op == "output")
    value = output.args[0]
    with graph.inserting_before(output):
        # Tensor comparisons across output leaves must share one FX tracer.
        tracer = fx.proxy.GraphAppendingTracer(graph)
        decision = decide(fx.node.map_arg(value, lambda n: fx.Proxy(n, tracer)))
        if not isinstance(decision, fx.Proxy):
            raise TypeError("Expected a traceable decision tensor")
    return output, value, decision.node


def _scores(graph, decide):
    """Expose only score tensors feeding the requested decision.

    The third field is a rank dimension, top-k options, or comparison threshold.
    Keep descriptors JSON-safe for recalibration checks on a fresh trace.
    """
    output, value, decision = _decision(graph, decide)
    needed = {decision}
    taps = []
    for n in reversed(list(graph.nodes)):
        if n not in needed:
            continue
        needed.update(n.all_input_nodes)
        if n.op not in {"call_function", "call_method"}:
            continue
        score = _argument(n, 0, "input")
        if not isinstance(score, fx.Node):
            continue
        op = getattr(n.target, "__name__", n.target)
        dim = _argument(n, 1, "dim")
        if op in ("argmax", "argmin", "max", "min") and isinstance(dim, int):
            if op in ("max", "min") and not any(
                user in needed
                and (
                    (user.target is getattr and user.args[1] == "indices")
                    or (user.target is operator.getitem and user.args[1] in (1, -1))
                )
                for user in n.users
            ):
                continue
            taps.append((score, "rank" if op.endswith("max") else "argmin", dim))
        elif op == "topk":
            k = _argument(n, 1, "k")
            dim = _argument(n, 2, "dim", -1)
            largest = _argument(n, 3, "largest", True)
            ordered = _argument(n, 4, "sorted", True)
            if (
                isinstance(k, int)
                and k > 0
                and isinstance(dim, int)
                and isinstance(largest, bool)
                and isinstance(ordered, bool)
            ):
                taps.append((score, "topk", [dim, k, largest, ordered]))
        elif op in _COMPARE:
            threshold = _argument(n, 1, "other")
            if isinstance(threshold, fx.Node):
                with graph.inserting_before(output):
                    score = graph.call_function(operator.sub, (score, threshold))
                threshold = 0
            if isinstance(threshold, (int, float)) and math.isfinite(threshold):
                taps.append((score, op, threshold))
    taps.reverse()
    output.args = ((value, tuple(t for t, _, _ in taps)),)
    return tuple((t.name, kind, spec) for t, kind, spec in taps)


class AutocastGraph:
    """Build once from FP32 eval weights. Programs inherit the caller's autocast mode."""

    def __init__(self, model):
        self.original = copy.deepcopy(model).eval()
        try:
            self.trace = fx.symbolic_trace(self.original)
        except (TimeoutError, torch.OutOfMemoryError):
            raise
        except Exception as exc:
            raise UnsupportedGraph(f"Cannot trace tensor computation: {exc}") from exc
        self.sites = {}
        for node in self.trace.graph.nodes:
            if node.op.startswith("call_"):
                op = op_name(node, self.trace)
                if (
                    node.kwargs.get("inplace") is True
                    or node.kwargs.get("out") is not None
                    or (
                        op.endswith("_")
                        and not op.endswith("__")
                        and op not in {"and_", "or_", "not_"}
                    )
                    or (
                        node.op == "call_module"
                        and getattr(
                            self.trace.get_submodule(node.target), "inplace", False
                        )
                    )
                ):
                    raise UnsupportedGraph(f"In-place FX operation at {node.name}")
            key = _site(node, self.trace)
            if key is not None:
                self.sites[node.name] = key
        self.names = tuple(dict.fromkeys(self.sites.values()))
        self.endpoint = next(reversed(self.sites.values()), None)

    def decision_sites(self, decide):
        # Start at the decision itself. The monitor graph also returns the
        # original model outputs, which can include unrelated auxiliary heads.
        graph = copy.deepcopy(self.trace.graph)
        try:
            _, _, root = _decision(graph, decide)
        except (TypeError, ValueError, fx.proxy.TraceError):
            # For opaque decisions conservatively retain all output ancestors.
            root = next(n for n in graph.nodes if n.op == "output")
        needed = {root}
        for node in reversed(list(graph.nodes)):
            if node in needed:
                needed.update(node.all_input_nodes)
        live = {self.sites.get(n.name) for n in needed}
        return tuple(name for name in self.names if name in live)

    def ranked(self, decide):
        """Rank kernel calls by distance to a decision, then group shared weights.

        Trace the decision only for hints. Opaque choices still admit verified
        interventions ranked by distance to the model output.
        """
        try:
            observed, taps = self.observe(decide)
            boundaries = {name for name, _, _ in taps}
        except (TypeError, ValueError, fx.proxy.TraceError):
            observed, boundaries = self.trace, set()
        parents = {
            n.name: tuple(p.name for p in n.all_input_nodes)
            for n in observed.graph.nodes
        }
        signals = {name: True for name in boundaries}
        signals[next(reversed(parents))] = False
        priority = propagate(parents, signals)
        grouped = dict.fromkeys(self.names, ())
        for node, site in self.sites.items():
            grouped[site] = max(grouped[site], priority.get(node, ()))
        return tuple(sorted(grouped, key=grouped.get, reverse=True))

    def compile(self, promoted=()):
        """Compile a frozen mask, with no tracing or Python interpreter per inference."""
        promoted = frozenset(promoted)
        unknown = promoted.difference(self.names)
        if unknown:
            raise ValueError(f"Unknown AMP sites {unknown}")
        module = fx.GraphModule(self.trace, copy.deepcopy(self.trace.graph))
        replacements = {}
        for node in module.graph.nodes:
            site = self.sites.get(node.name)
            if site not in promoted:
                continue
            if site not in replacements:
                name = "promote_" + node.name
                while hasattr(module, name):
                    name += "_"
                target = (
                    module.get_submodule(node.target)
                    if node.op == "call_module"
                    else node.target
                )
                module.add_module(name, _Promote(target))
                replacements[site] = name
            node.op, node.target = "call_module", replacements[site]
        module.recompile()
        return module

    def observe(self, decide):
        graph = copy.deepcopy(self.trace.graph)
        taps = _scores(graph, decide)
        module = fx.GraphModule(self.trace, graph)
        graph.eliminate_dead_code()
        module.recompile()
        return module, taps

    def gate(self, decide, config):
        observed, taps = self.observe(decide)
        if [list(t) for t in taps] != config["taps"]:
            raise ValueError("Decision sites changed since calibration")
        return RowGate(observed, self.trace, config)


def _rows(a, b):
    return (a != b).flatten(1).any(1) if a.ndim > 1 else a != b


def _rank_spec(kind, spec):
    if kind == "topk":
        return spec
    return spec, 1, kind == "rank", True


def _gap(score, kind, spec):
    if (
        not isinstance(score, torch.Tensor)
        or not score.ndim
        or not score.is_floating_point()
    ):
        return None
    work = score if score.dtype == torch.float64 else score.float()
    if kind in _COMPARE:
        margin = (work - spec).abs()
        margin = margin.masked_fill(~work.isfinite(), torch.nan)
        scale = work.abs().clamp_min(abs(spec))
    else:
        dim, k, largest, _ = _rank_spec(kind, spec)
        if dim % work.ndim == 0 or work.size(dim) < k:
            return None  # row replay cannot cover a reduction over the batch
        if not largest:
            work = -work
        # For ordered top-k, protect internal order as well as membership at k.
        count = min(k + 1, work.size(dim))
        top = work.topk(count, dim=dim).values
        winner = top.select(dim, 0)
        if count == 1:
            margin = torch.full_like(winner, torch.inf)
        else:
            margin, closest = (-top.diff(dim=dim)).min(dim)
        # A finite winner over only masked (-inf) runners has infinite
        # separation. Reserve NaN for invalid winners or ambiguous boundaries.
        invalid = ~winner.isfinite() | work.isnan().any(dim)
        margin = margin.masked_fill(invalid, torch.nan)
        bottom = work.masked_fill(~work.isfinite(), torch.inf).amin(dim)
        scale = winner - bottom
        if count > 1:
            # Bound the range by the two scores at the closest boundary.
            # A remote finite mask must not set the band for a close pair.
            # For low-precision taps, even a narrow span can be a whole
            # rounding step after a large common shift.
            index = closest.unsqueeze(dim)
            left = top.gather(dim, index).squeeze(dim)
            right = top.gather(dim, index + 1).squeeze(dim)
            magnitude = torch.maximum(left.abs(), right.abs())
            magnitude = magnitude.masked_fill(~magnitude.isfinite(), 0)
            scale = torch.minimum(scale, 2 * magnitude)
            if score.dtype in (torch.bfloat16, torch.float16):
                scale = torch.maximum(scale, magnitude)
    return margin.reshape(len(score), -1), scale.reshape(len(score), -1)


def _diverged(score, ref, kind, spec):
    if kind in _COMPARE:
        compare = _COMPARE[kind]
        return compare(score, spec) != compare(ref, spec)
    if kind == "topk":
        dim, k, largest, ordered = spec
        return (
            score.topk(k, dim, largest, ordered).indices
            != ref.topk(k, dim, largest, ordered).indices
        ).any(dim)
    choose = torch.argmax if kind == "rank" else torch.argmin
    return choose(score, spec) != choose(ref, spec)


def _risk(scores, config):
    masks = []
    for (_, kind, spec), score, threshold in zip(
        config["taps"], scores, config["thresholds"]
    ):
        if threshold is None:
            continue
        gap, scale = _gap(score, kind, spec)
        band = (scale * (2 * config["eps"])).clamp_min(threshold)
        masks.append(((gap <= band) | gap.isnan()).any(1))
    return torch.stack(masks).any(0)


class RowGate(nn.Module):
    """Replay independent rows of batch-first tensor inputs and outputs.

    Dynamic (default) uses nonzero, which synchronizes CUDA with the host.
    FP32 on a smaller batch may use a different kernel or reduction order:
    even independent rows need not be bitwise equal to full-batch FP32.
    Static always executes the original full batch in FP32 and selects by
    mask on device. This avoids data-dependent shapes and synchronization
    in replay for CUDA graph capture, at the full reference cost. The model
    itself must also support capture. Calibration is outside capture.
    """

    def __init__(self, observed, reference, config):
        super().__init__()
        self.observed, self.reference, self.config = observed, reference, config
        self.sync_mode = config.get("sync_mode", "dynamic")
        if self.sync_mode not in ("dynamic", "static"):
            raise ValueError("sync_mode must be dynamic or static")

    def run(self, *args):
        device = args[0].device.type
        if not torch.is_autocast_enabled(device):
            return self.reference(*args), torch.zeros(
                len(args[0]), dtype=torch.bool, device=args[0].device
            )
        if str(torch.get_autocast_dtype(device)) != self.config["dtype"]:
            raise ValueError("Autocast dtype changed since calibration")
        output, scores = self.observed(*args)
        mask = _risk(scores, self.config)
        with torch.autocast(device, enabled=False):
            result = _upcast(output)
            if self.sync_mode == "static":

                def select(a, b):
                    return torch.where(mask.view(-1, *([1] * (a.ndim - 1))), b, a)

                return tree_map(select, result, self.reference(*args)), mask
            rows = mask.nonzero().flatten()
            if rows.numel():
                inputs = tuple(x.index_select(0, rows) for x in args)
                exact = self.reference(*inputs)
                result = tree_map(lambda a, b: a.index_copy(0, rows, b), result, exact)
        return result, mask

    def forward(self, *args):
        return self.run(*args)[0]


@dataclass
class _Batch:
    args: tuple
    reference: torch.Tensor
    changed: torch.Tensor


@dataclass
class AutocastPlan:
    problem: AutocastProblem
    promoted: tuple
    program: nn.Module
    trials: list
    minimality: str

    def __call__(self, *args):
        return self.program(*args)

    def export_reproducer(self, path, **kwargs):
        from .repro import export_reproducer

        return export_reproducer(self, path, **kwargs)

    def fit_gate(self, *, sync_mode=None):
        """By default prefer a static repair if no unchanged row was supplied.

        Explicit "dynamic" enables sub-batch replay even in that case.
        "static" runs full batches without nonzero. See RowGate for CUDA
        synchronization and FP32 reduction semantics.
        """
        return self.problem.fit_gate(self, sync_mode=sync_mode)


@dataclass
class GateChoice:
    config: dict | None
    runtime: RowGate | None
    control_rate: float
    reason: str

    def select(
        self,
        plan,
        *,
        fast_cost=None,
        replay_cost=None,
        static_cost=None,
        monitor_cost=0.0,
        trigger_rate=None,
    ):
        """Prefer static unless an explicit, matched cost model predicts savings."""
        if self.runtime is None or None in (fast_cost, replay_cost, static_cost):
            return plan.program
        rate = self.control_rate if trigger_rate is None else trigger_rate
        if not 0 <= rate <= 1 or any(
            not math.isfinite(c) or c < 0
            for c in (fast_cost, replay_cost, static_cost, monitor_cost)
        ):
            raise ValueError("Expected a probability and finite nonnegative costs")
        if self.runtime.sync_mode == "static":
            rate = 1.0
        if fast_cost + monitor_cost + rate * replay_cost < static_cost:
            return self.runtime
        return plan.program


class AutocastProblem:
    """Search native AMP interventions on batched, deterministic, tensor decisions."""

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
        self.device = as_args(example)[0].device.type
        self.dtype, self.decide = fast_dtype, decision_fn
        self.cases, self.forwards, self.replays = [], 0, 0
        with self.amp(False):
            self.graph = AutocastGraph(model)
        try:
            self._calibrate(example, examples, controls)
        except UnsupportedGraph as exc:
            exc.fx_forwards = self.forwards
            raise

    def _calibrate(self, example, examples, controls):
        decision_fn = self.decide
        calibration = (example, *examples)
        for index, inputs in enumerate((*calibration, *controls)):
            args = as_args(inputs)
            values = []
            for enabled in (False, True):
                with self.amp(enabled):
                    # Python augmented assignment can mutate an input even
                    # when the FX graph only contains an out-of-place add.
                    native_args = tree_map(
                        lambda x: x.clone() if torch.is_tensor(x) else x, args
                    )
                    expected = self.graph.original(*native_args)
                    self.forwards += 1
                    if not same(native_args, args):
                        raise UnsupportedGraph("Native input mutation")
                    if is_dataclass(expected) or isinstance(expected, dict):
                        raise UnsupportedGraph(
                            "Structured model output requires eager replay"
                        )
                    try:
                        self.forwards += 1
                        output = self.graph.trace(*args)
                        faithful = same(expected, output)
                    except torch.OutOfMemoryError:
                        raise
                    except (
                        RuntimeError,
                        TypeError,
                        ValueError,
                        AttributeError,
                        IndexError,
                    ) as exc:
                        raise UnsupportedGraph(f"Cannot replay FX: {exc}") from exc
                    if not faithful:
                        raise UnsupportedGraph("Native eager and FX outputs differ")
                    values.append(decision_fn(output))
            ref, low = values
            if (
                not isinstance(ref, torch.Tensor)
                or ref.ndim == 0
                or len(ref) != len(args[0])
                or not len(ref)
            ):
                raise ValueError("Return one tensor decision per row")
            changed = _rows(ref, low)
            if index >= len(calibration) and changed.any():
                raise ValueError("Control already differs under autocast")
            self.cases.append(_Batch(args, ref, changed))

    def amp(self, enabled=True):
        return torch.autocast(self.device, dtype=self.dtype, enabled=enabled)

    @torch.no_grad()
    def solve(self, method="targeted"):
        g = self.graph
        trials, cache = [], {frozenset(): not any(c.changed.any() for c in self.cases)}

        def check(mask):
            key = frozenset(mask)
            if key not in cache:
                program = g.compile(key)
                misses = regressions = 0
                for c in self.cases:
                    with self.amp():
                        wrong = _rows(self.decide(program(*c.args)), c.reference)
                    self.forwards += 1
                    misses += int((wrong & c.changed).sum())
                    regressions += int((wrong & ~c.changed).sum())
                trials.append(
                    {"mask": sorted(key), "missed": misses, "regressions": regressions}
                )
                cache[key] = misses == regressions == 0
            return cache[key]

        minimality = "untested"
        if method not in ("targeted", "bisect", "ddmin"):
            raise ValueError(method)
        if check(()):
            return AutocastPlan(self, (), g.compile(), trials, minimality)
        sites = g.decision_sites(self.decide)
        if method == "targeted" and sites and check(sites[-1:]):
            mask, minimality = sites[-1:], "endpoint"
        elif not check(sites):
            raise UnsupportedGraph(
                "Even all recognized AMP sites failed to recover every row"
            )
        elif method == "bisect":
            mask, minimality = bisect_ends(sites, check), "contiguous"
        elif method == "ddmin":
            mask, minimality = ddmin(sites, check), "one-deletion-minimal"
        else:
            live = set(sites)
            ranked = tuple(s for s in g.ranked(self.decide) if s in live)
            selected, minimality = targeted(ranked, check)
            mask = tuple(site for site in sites if site in selected)
        return AutocastPlan(self, mask, g.compile(mask), trials, minimality)

    @torch.no_grad()
    def fit_gate(self, plan, *, sync_mode=None):
        """Opt in only for independent rows with all tensor inputs and outputs batch-first."""

        def static(reason):
            return GateChoice(None, None, 1.0, reason)

        automatic = sync_mode is None
        if automatic:
            sync_mode = "dynamic"
        if sync_mode not in ("dynamic", "static"):
            raise ValueError("sync_mode must be dynamic or static")
        if not plan.promoted:
            return static("identity")
        if any(
            not isinstance(x, torch.Tensor) or not x.ndim or len(x) != len(case.changed)
            for case in self.cases
            for x in case.args
        ):
            return static("non-batched input")
        try:
            observed, taps = self.graph.observe(self.decide)
        except (TypeError, ValueError, torch.fx.proxy.TraceError):
            return static("untraceable decision")
        if not taps:
            return static("no discrete margin")
        config = {
            "sync_mode": sync_mode,
            "taps": [list(t) for t in taps],
            "eps": torch.finfo(self.dtype).eps,
            "thresholds": [None] * len(taps),
            "dtype": str(self.dtype),
        }
        for c in self.cases:
            with self.amp():
                output, scores = observed(*c.args)
            with self.amp(False):
                _, oracle = observed(*c.args)
            self.forwards += 2
            if any(
                not isinstance(x, torch.Tensor)
                or not x.ndim
                or len(x) != len(c.changed)
                for x in torch.utils._pytree.tree_leaves(output)
            ):
                return static("non-batched output")
            unexplained = c.changed.clone()
            for i, ((_, kind, spec), score, ref) in enumerate(
                zip(taps, scores, oracle)
            ):
                gap = _gap(score, kind, spec)
                if gap is None:
                    continue
                if len(score) != len(c.changed):
                    return static("non-batched monitor")
                # Calibrate from actual branch divergences, not unrelated small gaps.
                diverged = _diverged(score, ref, kind, spec)
                # After a discrete fork, later scores can refer to different items or
                # histories. Their differences say nothing about rounding tolerance.
                first = diverged.reshape(len(score), -1) & unexplained[:, None]
                unexplained &= ~first.any(1)
                selected = gap[0][first]
                selected = selected[selected.isfinite()]
                width = 2 * float(selected.max()) if selected.numel() else 0.0
                config["thresholds"][i] = max(config["thresholds"][i] or 0.0, width)
        # Recurrent steps share weights. Reuse the widest observed band on the
        # same module, including steps with no observed errors.
        bands = {}

        def band_key(name, kind, spec):
            return (
                self.graph.sites.get(name, name),
                kind,
                tuple(spec) if isinstance(spec, list) else spec,
            )

        for tap, width in zip(taps, config["thresholds"]):
            site = band_key(*tap)
            if width is not None:
                bands[site] = max(width, bands.get(site, 0.0))
        config["thresholds"] = [bands.get(band_key(*tap)) for tap in taps]
        if all(t is None for t in config["thresholds"]):
            return static("no floating scores")
        gate = RowGate(observed, self.graph.trace, config)
        triggers = controls = 0
        for c in self.cases:
            with self.amp():
                result, mask = gate.run(*c.args)
                self.forwards += 1
                self.replays += int(sync_mode == "static" or mask.any())
                if not same(self.decide(result), c.reference):
                    return static("gate failed discovery or controls")
            triggers += int((~c.changed & mask).sum())
            controls += int((~c.changed).sum())
        if automatic and not controls:
            return static("no unchanged rows to validate selective replay")
        return GateChoice(
            config, gate, triggers / controls if controls else 1.0, "validated"
        )

"""Experimental, selective AMP replay for FX-traceable row-independent models.

Fit on discovery and controls only. Rebuild from the frozen config for new weights.
A local monitor can miss upstream errors, unobserved branches, or downstream
amplification. Neither monitor certifies a decision. In particular, these require
immutable FP32 eval weights and activations without in-place mutation.

Match a direct nn.Linear, F.linear or frozen right-hand mm/matmul feeding
last-axis L2 normalization, single-axis LayerNorm or RMSNorm. A division by
the same vector's keepdim L2 norm (optionally clamp_min) also matches.
An intervening residual, separate bias add, activation or norm + eps does
not. Zero pad vectors can trigger a whole row. The half-span band reduces
replay at the cost of observed misses on ordinary Gaussian queries, including
rounding in downstream scores. See docs/BENCHMARKS.md.
"""

from __future__ import annotations

import copy
import operator

import torch
from torch import fx, nn
from torch.nn import functional as F
from torch.utils._pytree import tree_map

from .autocast import _argument, _gap, _upcast
from .graph import UnsupportedGraph


def _fixed(root, node):
    """Resolve frozen operands only, including the common x @ W.T form."""
    if isinstance(node, fx.Node):
        if node.op == "get_attr":
            obj = root
            for part in node.target.split("."):
                obj = getattr(obj, part)
            if isinstance(obj, torch.Tensor):
                return obj.detach()
        if (node.op == "call_method" and node.target == "t") or (
            node.target is getattr and node.args[1] == "T"
        ):
            return _fixed(root, node.args[0]).t()
    raise UnsupportedGraph("Projection requires a frozen matrix and optional bias")


def _projection(root, y):
    """Return x, W, b in the convention y = x W.T + b."""
    if y.op == "call_module":
        layer = root.get_submodule(y.target)
        if isinstance(layer, nn.Linear):
            return _argument(y, 0, "input"), layer.weight, layer.bias
    if y.target is F.linear:
        bias = _argument(y, 2, "bias")
        return (
            _argument(y, 0, "input"),
            _fixed(root, _argument(y, 1, "weight")),
            _fixed(root, bias) if bias is not None else None,
        )
    if y.target in (operator.matmul, torch.matmul, torch.mm, "matmul", "mm"):
        key = "mat2" if y.target in (torch.mm, "mm") else "other"
        w = _fixed(root, _argument(y, 1, key))
        return _argument(y, 0, "input"), w.t(), None
    return None


def _normalization(root, node):
    """Match vector normalizations, verifying numerator identity for division."""
    y = _argument(node, 0, "input")
    if not isinstance(y, fx.Node):
        return None
    if node.op == "call_module":
        layer = root.get_submodule(node.target)
        if (
            isinstance(layer, (nn.LayerNorm, nn.RMSNorm))
            and len(layer.normalized_shape) == 1
        ):
            return y, isinstance(layer, nn.LayerNorm), -1
    if node.target in (F.layer_norm, F.rms_norm, torch.layer_norm, torch.rms_norm):
        shape = _argument(node, 1, "normalized_shape")
        if isinstance(shape, (tuple, list)) and len(shape) == 1:
            return y, node.target in (F.layer_norm, torch.layer_norm), -1
    if node.target is F.normalize and _argument(node, 1, "p", 2) == 2:
        return y, False, _argument(node, 2, "dim", 1)
    if node.target not in (operator.truediv, torch.div, "div"):
        return None
    norm = _argument(node, 1, "other")
    if not isinstance(norm, fx.Node):
        return None
    if norm.target in ("clamp_min", torch.clamp_min):
        norm = _argument(norm, 0, "input")
    if not isinstance(norm, fx.Node) or _argument(norm, 0, "input") is not y:
        return None
    if norm.target in (torch.linalg.vector_norm, torch.norm, "norm"):
        order = "ord" if norm.target is torch.linalg.vector_norm else "p"
        if _argument(norm, 1, order, 2) in (2, "fro") and _argument(norm, 3, "keepdim"):
            return y, False, _argument(norm, 2, "dim")
    return None


def _length(x):
    return torch.linalg.vector_norm(x.float(), dim=-1)


def _spectral_norm(weight):
    """Exact for small projections, deterministic power estimate otherwise."""
    w = weight.detach()
    if max(w.shape) <= 128:
        w = w.double()
        scale = w.abs().amax()
        unit = w / torch.where(scale > 0, scale, 1.0)
        return (torch.linalg.matrix_norm(unit, ord=2) * scale).float()

    # Avoid a wide SVD or a W.T @ W allocation. This can underestimate
    # the top singular value. Use the same start for calibration and replay
    # without advancing the caller's generator.
    with torch.autocast(w.device.type, enabled=False):
        rng = torch.Generator(device=w.device).manual_seed(0)
        v = torch.randn(w.shape[1], device=w.device, dtype=w.dtype, generator=rng)
        # One power step. The multiplicative scale cancels against the
        # frozen median for a fixed bias-free projection.
        u = F.normalize(w.mv(v), dim=0)
        return w.t().mv(u).norm()


class _Probe(nn.Module):
    """One local risk estimate per row. Zero denominators request replay."""

    def __init__(self, weight, bias, centered, dim, mechanism):
        super().__init__()
        if weight.ndim != 2 or weight.dtype != torch.float32:
            raise UnsupportedGraph("Expected a frozen FP32 matrix")
        self.dim = dim
        self.centered = centered
        self.mechanism = mechanism
        if mechanism == "spectral":
            op = _spectral_norm(weight)
            self.register_buffer("op", op)
            self.register_buffer(
                "offset",
                _length(bias.detach()) if bias is not None else op.new_zeros(()),
            )
        elif mechanism == "residual":
            self.register_buffer("w", weight.detach(), persistent=False)
            self.register_buffer(
                "b", bias.detach() if bias is not None else None, persistent=False
            )
        else:
            raise ValueError("Expected spectral or residual")

    def _center(self, y):
        return y - y.mean(-1, keepdim=True) if self.centered else y

    def forward(self, x, y):
        if y.ndim < 2 or self.dim not in (-1, y.ndim - 1):
            raise UnsupportedGraph("Expected a last-axis vector normalization")
        denom = _length(self._center(y.float()))
        if self.mechanism == "spectral":
            num = self.op * _length(x) + self.offset
        else:
            delta = F.linear(x.float(), self.w, self.b) - y.float()
            num = _length(self._center(delta))
        ratio = num / denom
        bad = ~ratio.isfinite() | ~denom.isfinite()
        return ratio.masked_fill(bad, torch.inf).reshape(len(x), -1).amax(1)


def _instrument(observed, config, mechanism):
    graph = observed.graph
    output = next(n for n in graph.nodes if n.op == "output")
    value, scores = output.args[0]
    # FX node identities, not module names, distinguish reused layers.
    paths = [[] for _ in scores]
    destinations = {node: set() for node in graph.nodes}
    for i, (score, width) in enumerate(zip(scores, config["thresholds"], strict=True)):
        if width is not None:
            destinations[score].add(i)
    for node in reversed(list(graph.nodes)):
        for parent in node.all_input_nodes:
            destinations[parent].update(destinations[node])
    probes, inputs, names = [], [], []
    for node in graph.nodes:
        if not destinations[node]:
            continue
        match = _normalization(observed, node)
        if match is None:
            continue
        y, centered, dim = match
        projection = _projection(observed, y)
        if projection is None:
            continue
        x, w, b = projection
        for tap in destinations[node]:
            paths[tap].append(len(probes))
        probes.append(_Probe(w, b, centered, dim, mechanism))
        inputs.append((x, y))
        names.append([node.name, y.name, centered, dim])
    if not probes:
        raise UnsupportedGraph(
            "No direct projection-normalization path to an active decision"
        )
    output.args = ((value, scores, tuple(inputs)),)
    graph.lint()
    observed.recompile()
    return nn.ModuleList(probes), names, paths


class ConditionedGate(nn.Module):
    """Dynamic row replay. Same subset-kernel caveat as autocast.RowGate.

    Build using fit_conditioning(problem, gate.config) or restore by passing
    (AutocastGraph(model), decision_fn, fitted.config). No refit on restore.
    """

    def __init__(self, graph, decide, config):
        super().__init__()
        self.config = copy.deepcopy(config)
        if config.get("sync_mode", "dynamic") != "dynamic":
            raise ValueError("ConditionedGate requires dynamic row replay")
        self.reference = graph.trace
        self.observed, taps = graph.observe(decide)
        if [list(t) for t in taps] != config["taps"]:
            raise ValueError("Decision sites changed since calibration")
        self.probes, sites, self.paths = _instrument(
            self.observed, config, config["mechanism"]
        )
        if "sites" in config and (
            sites != config["sites"] or self.paths != config["paths"]
        ):
            raise ValueError("Conditioning paths changed since calibration")
        self.config.update(sites=sites, paths=self.paths)

    def observe(self, *args):
        """Output, scores and uncalibrated per-site risks under ambient AMP."""
        output, scores, pairs = self.observed(*args)
        with torch.autocast(args[0].device.type, enabled=False):
            risks = [
                probe(x, y) for probe, (x, y) in zip(self.probes, pairs, strict=True)
            ]
            if any(len(v) != len(args[0]) for v in risks):
                raise UnsupportedGraph("Projection changed the batch dimension")
            return output, scores, risks

    def mask(self, scores, risks):
        cfg = self.config
        gains = [
            (risk / center).clamp_min(1)
            for risk, center in zip(risks, cfg["medians"], strict=True)
        ]
        mask = torch.zeros_like(gains[0], dtype=torch.bool)
        for (_, kind, spec), score, threshold, path in zip(
            cfg["taps"], scores, cfg["thresholds"], self.paths, strict=True
        ):
            if threshold is None:
                continue
            gap, span = _gap(score, kind, spec)
            # Halving the guarded scale saves replays but can miss flips.
            # Only narrow the band on a monitored path.
            radius = span * 0.5 if path else span
            band = (radius * (2 * cfg["eps"])).clamp_min(threshold)
            if path:
                gain = gains[path[0]]
                for i in path[1:]:
                    gain = torch.maximum(gain, gains[i])
                mask |= ~gain.isfinite()
                band = band * gain[:, None]
            mask |= (gap.isnan() | (gap <= band)).any(1)
        return mask

    def run(self, *args):
        device = args[0].device
        if not torch.is_autocast_enabled(device.type) or not len(args[0]):
            return self.reference(*args), torch.zeros(
                len(args[0]), device=device, dtype=torch.bool
            )
        if str(torch.get_autocast_dtype(device.type)) != self.config["dtype"]:
            raise ValueError("Autocast dtype changed since calibration")
        output, scores, risks = self.observe(*args)
        with torch.autocast(device.type, enabled=False):
            mask = self.mask(scores, risks)
            rows = mask.nonzero().flatten()
            result = _upcast(output)
            if rows.numel():
                exact = self.reference(*(x.index_select(0, rows) for x in args))
                result = tree_map(lambda a, b: a.index_copy(0, rows, b), result, exact)
            return result, mask

    def forward(self, *args):
        return self.run(*args)[0]


@torch.no_grad()
def fit_conditioning(problem, config, *, mechanism="spectral"):
    """Freeze positive finite medians over discovery and controls only.

    Refuse a degenerate calibration or a narrower radius losing a known decision.
    """
    gate = ConditionedGate(
        problem.graph, problem.decide, dict(config, mechanism=mechanism)
    )
    with problem.amp():
        samples = [gate.observe(*case.args)[2] for case in problem.cases]
        medians = []
        for site in zip(*samples, strict=True):
            values = torch.cat(site)
            valid = values[values.isfinite() & (values > 0)]
            if not valid.numel():
                raise UnsupportedGraph("No positive finite conditioning scale")
            medians.append(float(valid.median()))
        gate.config["medians"] = medians
        for case in problem.cases:
            if not torch.equal(problem.decide(gate(*case.args)), case.reference):
                raise UnsupportedGraph("Conditioned gate failed discovery or controls")
    return gate

"""Discovery sees FX nodes. Inference runs ordinary generated tensor code."""

from __future__ import annotations

import copy
from dataclasses import dataclass

import torch
from torch import fx, nn
from torch.utils._pytree import tree_flatten, tree_map


class UnsupportedGraph(ValueError):
    """The program does not satisfy the deterministic FX inference contract."""


def tensors(value):
    return [v for v in tree_flatten(value)[0] if isinstance(v, torch.Tensor)]


def cast(value, dtype):
    return tree_map(
        lambda x: (
            x.to(dtype) if isinstance(x, torch.Tensor) and x.is_floating_point() else x
        ),
        value,
    )


def as_args(example):
    return example if isinstance(example, tuple) else (example,)


def same(a, b):
    left, ls = tree_flatten(a)
    right, rs = tree_flatten(b)
    if ls != rs:
        return False
    for x, y in zip(left, right):
        if isinstance(x, torch.Tensor):
            if (
                not isinstance(y, torch.Tensor)
                or x.shape != y.shape
                or x.dtype != y.dtype
            ):
                return False
            if not torch.equal(x, y) and not torch.allclose(
                x, y, atol=0, rtol=0, equal_nan=True
            ):
                return False
        elif x != y:
            return False
    return True


# These inherit their operand's precision. Rounding at a reshape would invent a site.
_VIEWS = {
    "getitem",
    "getattr",
    "view",
    "view_as",
    "reshape",
    "reshape_as",
    "flatten",
    "unflatten",
    "detach",
    "contiguous",
    "expand",
    "expand_as",
    "permute",
    "transpose",
    "t",
    "movedim",
    "squeeze",
    "unsqueeze",
    "split",
    "chunk",
    "unbind",
    "select",
    "narrow",
    "repeat",
    "repeat_interleave",
    "clone",
    "size",
    "dim",
    "numel",
    "stride",
    "is_floating_point",
}
_RANDOM = {
    "rand",
    "rand_like",
    "randn",
    "randn_like",
    "multinomial",
    "bernoulli",
    "randint",
}


def op_name(node, root):
    if node.op == "call_module":
        return type(root.get_submodule(node.target)).__name__.lower()
    return getattr(node.target, "__name__", str(node.target))


class _Observe(fx.Interpreter):
    def __init__(self, module):
        super().__init__(module)
        self.values = {}

    def run_node(self, node):
        value = super().run_node(node)
        self.values[node] = value
        return value


@dataclass(frozen=True)
class Site:
    name: str
    op: str
    parents: tuple[str, ...]
    flops: int | None


def _flops(op, node, args, output, root):
    """Shape-based mathematical FLOPs. Leave unknown kernels out of the denominator."""
    ts = tensors(args)
    outs = tensors(output)
    if not ts or not outs:
        return None
    n = outs[0].numel()
    if op in {"matmul", "mm", "bmm", "linear", "mv", "dot"} and ts[0].ndim:
        return 2 * n * ts[0].shape[-1]
    if op == "addmm" and len(ts) >= 2:
        return 2 * n * ts[1].shape[-1]
    if op in {"conv1d", "conv2d", "conv3d"}:
        w = (
            root.get_submodule(node.target).weight
            if node.op == "call_module"
            else ts[1]
        )
        return 2 * n * w[0].numel()
    if op in {
        "add",
        "sub",
        "mul",
        "truediv",
        "div",
        "neg",
        "abs",
        "relu",
        "square",
        "clamp",
    }:
        return n
    if op in {"sum", "mean"}:
        return ts[0].numel()
    if op in {
        "_boundary",
        "gt",
        "ge",
        "lt",
        "le",
        "eq",
        "ne",
        "argmax",
        "argmin",
        "topk",
        "where",
        "stack",
        "cat",
    }:
        return 0
    return None


def _boundary(value):
    """Precision boundary for an input returned through views without arithmetic."""
    return value


def _expose_inputs(trace, tap):
    raw = set()
    for n in tuple(trace.graph.nodes):
        if n.op in {"placeholder", "get_attr"} or (
            n.op.startswith("call_")
            and op_name(n, trace) in _VIEWS
            and n.all_input_nodes
            and n.all_input_nodes[0] in raw
        ):
            raw.add(n)
            if n.name == tap:
                users = tuple(n.users)
                with trace.graph.inserting_after(n):
                    boundary = trace.graph.call_function(_boundary, (n,))
                for user in users:
                    user.replace_input_with(n, boundary)
                tap = boundary.name
        if n.op == "output":

            def expose(dep):
                if dep not in raw:
                    return dep
                return trace.graph.call_function(_boundary, (dep,))

            with trace.graph.inserting_before(n):
                n.args = fx.node.map_arg(n.args, expose)
    trace.recompile()
    return tap


def _parents(node, sites):
    pending = list(node.all_input_nodes)
    visited, result = set(), []
    while pending:
        dep = pending.pop()
        if dep in visited:
            continue
        visited.add(dep)
        if dep.name in sites:
            result.append(dep.name)
        else:
            pending.extend(dep.all_input_nodes)
    return tuple(result)


class Graph:
    """Frozen eval snapshots, one precision decision per FX call site."""

    def __init__(self, model, args, fast, reference, tap):
        if fast not in (torch.bfloat16, torch.float16) or reference not in (
            torch.float32,
            torch.float64,
        ):
            raise ValueError("Use bfloat16/float16 fast and float32/float64 reference")
        self.fast, self.reference, self.tap = fast, reference, tap
        # Functions must be pure. Copy modules so eval(), conversion and tracing do not mutate callers.
        eager = copy.deepcopy(model)
        if isinstance(eager, nn.Module):
            eager.eval()
        try:
            trace = fx.symbolic_trace(eager)
        except Exception as e:
            raise UnsupportedGraph(
                f"FX could not trace this computation ({e}). Expose tensor control flow "
                "with torch.where or trace an explicitly bounded submodule."
            ) from e
        self.tap = tap = _expose_inputs(trace, tap)
        self.banks = nn.Module()
        self.banks.hi = copy.deepcopy(trace).to(dtype=reference).eval()
        self.banks.lo = copy.deepcopy(trace).to(dtype=fast).eval()
        self.eager = {True: copy.deepcopy(eager), False: eager}
        self.nodes = {n.name: n for n in self.banks.hi.graph.nodes}
        if tap is not None and (
            tap not in self.nodes or self.nodes[tap].op == "output"
        ):
            raise ValueError(f"Unknown tap {tap!r}, available nodes {list(self.nodes)}")
        self.output = next(n for n in self.nodes.values() if n.op == "output")
        for n in self.nodes.values():
            op = op_name(n, trace)
            if n.op.startswith("call_") and (
                op in _RANDOM
                or op.endswith("_")
                and not op.endswith("__")
                and op not in {"and_", "or_", "not_"}
                or n.kwargs.get("inplace") is True
                or n.kwargs.get("out") is not None
                or n.op == "call_module"
                and getattr(trace.get_submodule(n.target), "inplace", False)
            ):
                raise UnsupportedGraph(
                    f"Mutation or randomness at {n.name} is unsupported"
                )
        observer = _Observe(self.banks.hi)
        observer.run(*cast(args, reference))
        values = {n.name: value for n, value in observer.values.items()}
        low_observer = _Observe(self.banks.lo)
        low_observer.run(*cast(args, fast))
        low_values = {n.name: v for n, v in low_observer.values.items()}
        self.dtypes = {}
        self.kinds = {}
        self.sites = {}
        self.inherits = set()
        for n in self.nodes.values():
            value = values[n.name]
            floats = [t for t in tensors(value) if t.is_floating_point()]
            self.kinds[n.name] = (
                ("tensor" if isinstance(value, torch.Tensor) else "tree")
                if floats
                else None
            )
            if floats:
                self.dtypes[n.name] = {
                    True: floats[0].dtype,
                    False: next(
                        t.dtype
                        for t in tensors(low_values[n.name])
                        if t.is_floating_point()
                    ),
                }
            if not n.op.startswith("call_"):
                continue
            op = op_name(n, trace)
            if op in _VIEWS:
                self.inherits.add(n.name)
                continue
            inputs = fx.node.map_arg((n.args, n.kwargs), lambda dep: values[dep.name])
            if not any(t.is_floating_point() for t in tensors(inputs)) and not (
                n.op == "call_module" and floats
            ):
                continue
            self.sites[n.name] = Site(
                n.name, op, _parents(n, self.sites), _flops(op, n, inputs, value, trace)
            )
        self.names = tuple(self.sites)
        self.sinks = (
            (tap,)
            if tap in self.sites
            else _parents(self.nodes[tap] if tap else self.output, self.sites)
        )
        self.endpoint = next(
            (name for name in reversed(self.names) if name in self.sinks), None
        )
        self.ancestors = set(self.sinks)
        for name in reversed(self.names):
            if name in self.ancestors:
                self.ancestors.update(self.sites[name].parents)

    def original(self, args, high):
        dtype = self.reference if high else self.fast
        if isinstance(self.eager[high], nn.Module):
            self.eager[high].to(dtype=dtype)
        return self.eager[high](*cast(args, dtype))

    def affected(self, promoted):
        result = set(promoted)
        for node in self.nodes.values():
            if any(dep.name in result for dep in node.all_input_nodes):
                result.add(node.name)
        return result

    def build(self, promoted, *, capture=(), inspect=False, replay=False, cut=None):
        """Emit straight-line FX. Replay receives the unaffected frontier as arguments."""
        promoted = frozenset(promoted)
        if not promoted.issubset(self.sites):
            raise ValueError(
                f"Unknown precision sites {promoted.difference(self.sites)}"
            )
        graph = fx.Graph()
        env, precision, conversions, attrs = {}, {}, {}, {}
        frontier = []
        affected = self.affected(promoted if cut is None else cut) if replay else None

        def read(n):
            if n not in env:
                if n.op == "get_attr":
                    return attr(n, True)
                frontier.append(n.name)
                env[n] = graph.placeholder("saved_" + n.name)
            return env[n]

        def attr(n, high):
            key = (n, high)
            if key not in attrs:
                attrs[key] = graph.get_attr(("hi." if high else "lo.") + n.target)
            return attrs[key]

        def convert(n, high):
            if n.op == "get_attr":
                return attr(n, high)
            value = read(n)
            kind = self.kinds[n.name]
            if (
                not kind
                or precision.get(n) == high
                or (
                    n.op not in {"placeholder", "get_attr"}
                    and n.name not in self.inherits
                    and self.dtypes[n.name][True] == self.dtypes[n.name][False]
                )
            ):
                return value
            key = n, high
            if key not in conversions:
                dtype = self.dtypes[n.name][high]
                if kind == "tensor":
                    conversions[key] = graph.call_method("to", (value, dtype))
                else:
                    conversions[key] = graph.call_function(cast, (value, dtype))
            return conversions[key]

        for n in self.nodes.values():
            if n.op == "output":
                break
            if n.op == "placeholder":
                if not replay:
                    env[n] = graph.create_node("placeholder", n.name, n.args)
                continue
            if n.op == "get_attr":
                continue
            high = n.name in promoted
            site = n.name in self.sites
            if site:
                precision[n] = high
            elif n.name in self.inherits and n.all_input_nodes:
                precision[n] = precision.get(n.all_input_nodes[0])
            if replay and n.name not in affected:
                continue

            def arg(dep, high=high, site=site):
                return convert(dep, high) if site else read(dep)

            target = n.target
            if n.op == "call_module":
                target = ("hi." if high else "lo.") + target
            env[n] = graph.create_node(
                n.op,
                target,
                fx.node.map_arg(n.args, arg),
                fx.node.map_arg(n.kwargs, arg),
                name=n.name,
            )
        out = fx.node.map_arg(self.output.args[0], read)
        if inspect:
            tapped = read(self.nodes[self.tap]) if self.tap else out
            out = (out, tapped, tuple(read(self.nodes[name]) for name in capture))
        graph.output(out)
        graph.lint()
        program = fx.GraphModule(self.banks, graph).eval()
        return (program, tuple(frontier)) if replay else program

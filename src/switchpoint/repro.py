"""Export one self-contained decision-cone replay. PyTorch is its only dependency."""

from __future__ import annotations

import ast
import base64
import inspect
import io
import re
import textwrap
import zlib
from pathlib import Path

import torch
from torch.fx.experimental.proxy_tensor import make_fx

from .benchmark import flop_counts
from .graph import same, tensors
from .runtime import Gate


def _decision_source(fn, explicit):
    if explicit:
        return explicit
    if fn is torch.argmax:
        return "decide = torch.argmax"
    try:
        module = ast.parse(textwrap.dedent(inspect.getsource(fn)))
        definitions = [
            n
            for n in module.body
            if isinstance(n, ast.FunctionDef) and n.name == fn.__name__
        ]
        if definitions:
            node = definitions[0]
            node.name, node.decorator_list, node.returns = "decide", [], None
            for arg in node.args.args:
                arg.annotation = None
            source = ast.unparse(node)
        else:
            lambdas = [n for n in ast.walk(module) if isinstance(n, ast.Lambda)]
            if len(lambdas) != 1:
                raise ValueError
            source = "decide = " + ast.unparse(lambdas[0])
        bindings = inspect.getclosurevars(fn)
        constants = []
        for name, value in {**bindings.globals, **bindings.nonlocals}.items():
            if value is torch:
                constants.append(f"{name} = torch")
            elif value is torch.nn.functional:
                constants.append(f"{name} = torch.nn.functional")
            else:
                literal = repr(value)
                ast.literal_eval(literal)
                constants.append(f"{name} = {literal}")
        return "\n".join([*constants, source])
    except (OSError, TypeError, ValueError, SyntaxError, AttributeError) as exc:
        raise ValueError(
            "Pass decision_source='def decide(y): ...' with self-contained Python code"
        ) from exc


def _lower(module, args, label, state):

    def trace(*xs):
        _, observation, values = module(*xs)
        return observation, values

    lowered = make_fx(trace)(*args)
    lowered.graph.eliminate_dead_code()
    lowered.recompile()
    if not same(lowered(*args), trace(*args)):
        raise ValueError(f"ATen export changed {label} observations")
    code = (
        lowered.code.strip()
        .replace("def forward(self, ", f"def {label}(")
        .replace("def forward(self)", f"def {label}()")
    )
    for n in lowered.graph.nodes:
        if n.op != "get_attr":
            continue
        value = getattr(lowered, n.target)
        key = f"{label}_{n.target}"
        state[key] = value.detach().cpu() if isinstance(value, torch.Tensor) else value
        code = re.sub(r"self\." + re.escape(n.target) + r"\b", f"data[{key!r}]", code)
    return code


_RUN = """
def first_tensor(x):
    return next((v for v in torch.utils._pytree.tree_leaves(x) if torch.is_tensor(v)), None)

def gap(x):
    if x is None or not x.is_floating_point() or not x.numel():
        return None
    if x.ndim and x.shape[-1] > 1:
        a, b = x.double().topk(2, dim=-1).values.unbind(-1)
        return (a - b).min().item()
    return x.abs().min().item()

def bench(fn):
    args = data[fn.__name__]
    for _ in range(3):
        fn(*args)
    if cuda:
        torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(30):
        fn(*args)
    if cuda:
        torch.cuda.synchronize()
    return round((time.perf_counter() - start)*1e6/30, 2)

def label(value):
    return torch.utils._pytree.tree_map(lambda v: v.tolist() if torch.is_tensor(v) else v, value)

with torch.inference_mode():
    r, rv = reference(*data["reference"])
    f, fv = fast(*data["fast"])
    p, pv = fixed(*data["fixed"])
    results = [label(decide(y)) for y in (r, f, p)]
    print("reference / fast / repaired", results)
    assert results[0] != results[1], "flip missing on this backend"
    assert results[0] == results[2], "repair failed on this backend"
    print("site | max error | reference gap | fast gap | repaired gap")
    for name, a, b, c in zip(names, rv, fv, pv):
        x, y, z = map(first_tensor, (a, b, c))
        if x is not None and y is not None and x.numel() and x.shape == y.shape:
            err = (x.double() - y.double()).abs().max().item()
            print(name, err, gap(x), gap(y), gap(z), sep=" | ")
    print("promoted", promoted, "recognized full-graph FLOPs", flops)
    print("instrumented replay us", {fn.__name__: bench(fn) for fn in (reference, fast, fixed)})
    print("verified observed flip and recovery")
"""


@torch.no_grad()
def emit(plan, path, *, index, decision_source, compact):
    if isinstance(plan.runtime, Gate):
        raise TypeError("Export the static repair before adding a runtime gate")
    case = plan.problem.cases[index]
    if not case.changed or not plan.passed[index]:
        raise ValueError("Choose a case with an observed flip and a successful repair")
    graph = plan.problem.graph
    kept = graph.affected(plan.promoted) if compact else set(graph.names)
    names = tuple(n for n in graph.names if n in graph.ancestors and n in kept)
    decide = _decision_source(plan.problem.decision_fn, decision_source)
    state, functions = {}, []
    frontier = ()
    for label, mask in (
        ("reference", graph.names),
        ("fast", ()),
        ("fixed", plan.promoted),
    ):
        if compact:
            # Freeze the *same* low-precision boundary for fast and repaired runs.
            # The reference receives its own boundary values from the reference pass.
            module, frontier = graph.build(
                mask, inspect=True, capture=names, replay=True, cut=plan.promoted
            )
            if label == "fixed":
                inputs = state["fast"]
            else:
                inputs = graph.build(mask, inspect=True, capture=frontier)(*case.args)[
                    2
                ]
                inputs = torch.utils._pytree.tree_map(
                    lambda t: t.detach().clone() if isinstance(t, torch.Tensor) else t,
                    inputs,
                )
        else:
            module = graph.build(mask, inspect=True, capture=names)
            inputs = case.args
        expected = case.fast if label == "fast" else case.reference
        if not same(plan.problem.decision_fn(module(*inputs)[1]), expected):
            raise ValueError(f"Cut changed the {label} decision. Try compact=False")
        state[label] = inputs
        functions.append(_lower(module, inputs, label, state))
    buf = io.BytesIO()
    torch.save(state, buf)
    blob = base64.b85encode(zlib.compress(buf.getvalue(), level=9)).decode()
    cuda = any(t.is_cuda for t in tensors(case.args))
    target = next((str(t.device) for t in tensors(case.args) if t.is_cuda), "cpu")
    header = f'''"""One frozen example. Run with Python and PyTorch on the original backend."""
import base64, io, time, zlib
import torch
from torch import device
cuda = {cuda}
payload = (
{textwrap.indent(chr(10).join(repr(blob[i : i + 88]) for i in range(0, len(blob), 88)), "    ")}
)
data = torch.load(io.BytesIO(zlib.decompress(base64.b85decode(payload))), map_location={target!r}, weights_only=True)
# Live-ins at the cut, saved once for both fast and fixed. Reference has its own.
frontier = {frontier!r}
assert data["fast"] is data["fixed"]
names = {names!r}
promoted = {plan.promoted!r}
flops = {flop_counts(graph, plan.promoted)!r}
'''
    source = "\n\n".join([header, decide, *functions, _RUN])
    compile(source, str(path), "exec")
    path = Path(path)
    path.write_text(source, encoding="utf-8")
    return path


@torch.no_grad()
def export_reproducer(plan, path):
    """Freeze the smallest tested batch that keeps the observed native decision flip.

    The traced ATen program contains decisions, weights, inputs and the real AMP
    cast boundaries. It does not pickle a model or import its source package.
    """
    p = plan.problem
    c = p.cases[0]
    if not c.changed.any():
        raise ValueError("No observed decision flip")

    def run(*args):
        with torch.autocast(p.device, enabled=False):
            ref = p.decide(p.graph.trace(*args))
        with torch.autocast(p.device, dtype=p.dtype, cache_enabled=False):
            fast = p.decide(p.graph.trace(*args))
            fixed = p.decide(plan.program(*args))
        return ref, fast, fixed

    with p.amp(False):
        args = c.args
        original = run(*args)
        if same(original[0], original[1]) or not same(original[0], original[2]):
            raise ValueError("Expected a flip and a successful static repair")
        # Singleton execution can change the kernel. Require identical decisions.
        if all(x.ndim and len(x) == len(c.changed) for x in args):
            for i in c.changed.nonzero().flatten().tolist():
                trial = tuple(x[i : i + 1].clone() for x in args)
                if same(run(*trial), tuple(y[i : i + 1] for y in original)):
                    args = trial
                    break
        lowered = make_fx(run, _error_on_data_dependent_ops=False)(*args)
        before = sum(n.op.startswith("call_") for n in lowered.graph.nodes)
        lowered.graph.eliminate_dead_code()
        lowered.recompile()
        after = sum(n.op.startswith("call_") for n in lowered.graph.nodes)
        expected = run(*args)
        if not same(lowered(*args), expected):
            raise ValueError("Lowering changed the native decisions")

    state = {"args": args, "expected": expected}
    code = lowered.code.replace("def forward(self, ", "def reproduce(")
    for node in lowered.graph.nodes:
        if node.op == "get_attr":
            state[node.target] = getattr(lowered, node.target).detach()
            code = re.sub(
                r"self\." + re.escape(node.target) + r"\b",
                f"data[{node.target!r}]",
                code,
            )
    buf = io.BytesIO()
    torch.save(state, buf)
    blob = base64.b85encode(zlib.compress(buf.getvalue())).decode()
    source = f'''"""Frozen tensor program. Run on the originating PyTorch backend."""
import base64, io, zlib
from math import inf, nan
import torch
from torch import device

torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32 = False
promoted = {plan.promoted!r}
rows = {len(args[0])}, {len(c.changed)}
aten_calls = {after}, {before}
{code}
payload = (
{textwrap.indent(chr(10).join(repr(blob[i : i + 96]) for i in range(0, len(blob), 96)), "    ")}
)
data = torch.load(io.BytesIO(zlib.decompress(base64.b85decode(payload))), weights_only=True)
with torch.no_grad():
    ref, low, fixed = reproduce(*data["args"])
    for actual, expected in zip((ref, low, fixed), data["expected"]):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert not torch.equal(ref, low) and torch.equal(ref, fixed)
    print("reference, autocast, repaired", ref.tolist(), low.tolist(), fixed.tolist())
    print("verified", promoted, "rows kept/total", rows, "ATen calls after/before DCE", aten_calls)
'''
    path = Path(path)
    compile(source, str(path), "exec")
    path.write_text(source)
    return path

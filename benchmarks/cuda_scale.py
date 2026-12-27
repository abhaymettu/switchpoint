"""Functional and CUDA profiles for the public GPU-scale workloads.

Run python -m benchmarks.cuda_scale functional or, on a native BF16 GPU,
python -m benchmarks.cuda_scale cuda --sweep --output raw.json.
The launcher pack can supply a public shape/seed recipe as the second argument.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from copy import deepcopy
from pathlib import Path
from typing import NamedTuple

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from workloads.gpu_scale import Translation, build

from . import cuda_harness as h

# One row is one gate and one task decision. Development and evaluation use
# different draws. These are public probes, separate from any sealed test set.
PROFILE = {
    "G1": {"n": 16384, "seed": 81011},
    "G2": {"n": 96, "seq_len": 32, "seed": 81012},
}
DEV = {"G1": {"n": 1536, "seed": 55731}, "G2": {"n": 160, "seed": 55732}}
STAGES = {"G1": ("proj", "router"), "G2": ("metric", "read")}
GATES = ("R2", "SP-gated")


class Prediction(NamedTuple):
    decision: torch.Tensor
    logits: torch.Tensor
    internal: torch.Tensor
    triggered: torch.Tensor | None


def methods(name):
    return ("B1", "B0", "R1", *STAGES[name], "SP-static", *GATES)


def margin(scores):
    first, second = scores.float().topk(2).values.unbind(-1)
    return first - second


def _call(module, promote, *args):
    if not promote:
        return module(*args)
    with torch.amp.autocast(args[0].device.type, enabled=False):
        return module(*(x.float() for x in args))


def _rows(scores, tau, override):
    flags = margin(scores) < tau
    if override is not None:
        # Still execute the gate on every forced timing path.
        flags = override
    return flags, flags.nonzero().flatten()


def _replace(base, rows, new):
    return base.float().index_copy(0, rows, new)


@torch.inference_mode()
def predict(model, inputs, method, tau=None, override=None):
    """Run the actual stages, optionally recomputing only selected rows."""
    moe = isinstance(model, Translation)
    name = "G1" if moe else "G2"
    if method not in methods(name) or (method in GATES and tau is None):
        raise ValueError("unknown method or missing gate threshold")
    promote = STAGES[name] if method == "SP-static" else (method,)
    flags = None
    device = inputs[0].device.type
    with torch.amp.autocast(device, dtype=torch.bfloat16, enabled=method != "B1"):
        x = model.prepare(inputs[0])
        if moe:
            hidden = _call(model.proj, "proj" in promote, x)
            scores = _call(model.router, "router" in promote, hidden)
            if method == "SP-gated":
                flags, rows = _rows(scores, tau, override)
                if rows.numel():
                    with torch.amp.autocast(device, enabled=False):
                        replay = model.router(
                            model.proj(x.index_select(0, rows).float())
                        )
                    scores = _replace(scores, rows, replay)
            hiddens = model.experts(x, scores.argmax(-1))
        else:
            projected = _call(model.metric, "metric" in promote, inputs[1])
            retrieved, scores = _call(model.read, "read" in promote, projected, x)
            if method == "SP-gated":
                flags, rows = _rows(scores, tau, override)
                if rows.numel():
                    with torch.amp.autocast(device, enabled=False):
                        keys = model.metric(inputs[1].index_select(0, rows).float())
                        replay, precise = model.read(
                            keys, x.index_select(0, rows).float()
                        )
                    retrieved = _replace(retrieved, rows, replay)
                    scores = _replace(scores, rows, precise)
            hiddens = model.finish(x, retrieved)
        logits = _call(model.head, method == "R1", hiddens)
        if method == "R2":
            flags, rows = _rows(logits, tau, override)
            if rows.numel():
                replay = _call(model.head, True, hiddens.index_select(0, rows))
                logits = _replace(logits, rows, replay)
        return Prediction(logits.argmax(-1), logits, scores, flags)


def calibrate(name, reference, mixed, head):
    """Exact strict-inequality sweep from three discovery passes.

    Every possible final-margin mask is a prefix of the sorted distinct
    margins. A prefix changes only those decisions, so cumulative correctness
    deltas score every threshold without further model runs. Prefer fewer
    regressions, then more fixes, then fewer recomputations.
    """
    gaps = margin(mixed.logits).cpu()
    gap, order = gaps.sort()
    control = (mixed.decision == reference.decision).cpu()[order]
    correct = (head.decision == reference.decision).cpu()[order]
    _, counts = gap.unique_consecutive(return_counts=True)
    cuts = counts.cumsum(0) - 1
    fixes = (~control & correct).long().cumsum(0)
    breaks = (control & ~correct).long().cumsum(0)
    thresholds = torch.nextafter(gap, torch.full_like(gap, torch.inf))
    candidates = [(0, 0, 0, 0.0)] + [
        (int(breaks[k]), -int(fixes[k]), k + 1, float(thresholds[k]))
        for k in cuts.tolist()
    ]
    bad, negative_fixes, k, tau = min(candidates)
    # Cover the largest observed internal error margin with a guard band.
    # Starting bounds cover one or more observed BF16 bins on the pilot draws.
    grid = (0.025, 0.05, 0.1) if name == "G1" else (1.5, 3.0, 6.0)
    observed = margin(mixed.internal)[mixed.decision != reference.decision]
    last = float(observed.max()) if observed.numel() else 0.0
    inner = next((t for t in grid if t > last), last + grid[0])
    return {
        "thresholds": {"R2": tau, "SP-gated": inner},
        "R2_masks": len(candidates),
        "R2_fit": {"triggers": k, "fixes": -negative_fixes, "regressions": bad},
        "R2_best_possible_fixes": int(fixes[-1]),
        "max_internal_flip_margin": last,
        "additional_sweep_forwards": 0,
    }


class Gemms(TorchDispatchMode):
    """Observe the operands after autocast, including repeated gated calls."""

    def __init__(self):
        super().__init__()
        self.records = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func in (torch.ops.aten.mm.default, torch.ops.aten.bmm.default):
            a, b = args[:2]
            self.records.append(
                {
                    "shape_a": list(a.shape),
                    "shape_b": list(b.shape),
                    "dtype": str(a.dtype),
                    "flops": 2 * a.numel() * b.size(-1),
                }
            )
            if a.dtype != b.dtype:
                raise ValueError("mixed GEMM operand dtypes")
        return func(*args, **(kwargs or {}))


def measured_forward(model, inputs, method, tau=None):
    """Count each stage once via cuda_harness FlopCounterMode, outside timing."""
    observer = Gemms()
    output = []

    def run():
        output.append(predict(model, inputs, method, tau))

    # Observe below the counter, which decomposes linear and matmul into
    # mm/bmm in inference mode.
    with observer:
        counts = h.footprint(model, run, ())
    all_ops = sum(r["flops"] for r in observer.records)
    high = sum(r["flops"] for r in observer.records if r["dtype"] == "torch.float32")
    if all_ops != counts["counted_flops"] or all_ops != sum(
        counts["stage_flops"].values()
    ):
        raise RuntimeError("GEMM dispatch trace and stage FLOP counter disagree")
    counts.update(
        promoted_flop_pct=100 * high / all_ops, fp32_flops=high, gemms=observer.records
    )
    return output[0], counts


def fidelity(reference, mixed, pred, target, latent, split):
    """Keep controls separate and score against the independent task labels."""
    flipped = mixed.decision != reference.decision
    result = {}
    for label, rows in zip(split, (flipped, ~flipped), strict=True):
        if not rows.any():
            result[label] = {"n": 0, "matches": 0}
            continue
        cost = (pred.decision[rows] != target[rows]).float()
        base_cost = (mixed.decision[rows] != target[rows]).float()
        metrics = h.fidelity(
            reference.decision[rows], pred.decision[rows], cost, base_cost
        )
        metrics.update(
            indices=rows.nonzero().flatten().tolist(),
            internal_matches=int(
                (pred.internal[rows].argmax(-1) == latent[rows]).sum()
            ),
            min_output_margin=float(margin(pred.logits[rows]).min()),
            internal_ties=int((margin(pred.internal[rows]) == 0).sum()),
        )
        if pred.triggered is not None:
            flags = pred.triggered[rows]
            metrics.update(
                triggers=int(flags.sum()),
                trigger_rate=float(flags.double().mean()),
                trigger_wilson95=h.wilson(int(flags.sum()), len(flags)),
            )
        result[label] = metrics
    return result


def observe(name, model, batch, config=None, split=("flips", "controls")):
    """Use config from a prior discovery pass for all held-out evaluation."""
    inputs, target, latent = batch
    rows = []
    preds = {}
    for method in methods(name):
        if method == "R2" and config is None:
            config = calibrate(name, preds["B1"], preds["B0"], preds["R1"])
        tau = config["thresholds"].get(method) if config else None
        pred, counts = measured_forward(model, inputs, method, tau)
        if target.is_cuda:
            # FlopCounterMode can decompose operators. Check the uninstrumented
            # inference path actually used by the CUDA timer before reporting.
            native = predict(model, inputs, method, tau)
            if not torch.equal(native.decision, pred.decision) or (
                pred.triggered is not None
                and not torch.equal(native.triggered, pred.triggered)
            ):
                raise RuntimeError("instrumentation changed decisions or triggers")
            pred = native
        preds[method] = pred
        rows.append({"name": name, "method": method, "errors": [], "footprint": counts})
    ref, base = preds["B1"], preds["B0"]
    for row in rows:
        pred = preds[row["method"]]
        row["slices"] = fidelity(ref, base, pred, target, latent, split)
    return rows, config


def forced_masks(n, device):
    """Exact row fractions across 100 calls, even for nonmultiples of 100."""
    yield "empirical", [None] * 100
    generator = torch.Generator().manual_seed(871)
    order = torch.randperm(n, generator=generator)
    for pct in (0, 100, 1, 5, 10, 25):
        sizes = [((i + 1) * n * pct) // 100 - (i * n * pct) // 100 for i in range(100)]
        masks = {k: (order < k).to(device) for k in set(sizes)}
        yield f"forced_{pct}", [masks[k] for k in sizes]


def time_cases(model, inputs, rows, config, sweep, deadline=None):
    timings = {}
    for row in rows:
        method = row["method"]
        tau = config["thresholds"].get(method)
        for label, masks in forced_masks(len(inputs[0]), inputs[0].device):
            if label != "empirical" and (not sweep or method not in GATES):
                break

            def call(i, method=method, tau=tau, masks=masks):
                return predict(model, inputs, method, tau, masks[i]).decision

            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError("CUDA budget exhausted before completing all paths")
            result = h.measure(call)
            if method in GATES:
                result["trigger_rate"] = (
                    sum(x["triggers"] for x in row["slices"].values() if x["n"])
                    / len(inputs[0])
                    if label == "empirical"
                    else int(label.split("_")[1]) / 100
                )
            key = method if label == "empirical" else method + "_" + label
            timings[key] = result
            row.setdefault("timings", {})[label] = result
    h.compare(timings)


def _on_device(model, spec, device):
    inputs, target, latent = model.sample(**spec)
    return tuple(x.to(device) for x in inputs), target.to(device), latent.to(device)


@torch.inference_mode()
def suite(public_profile, cuda, sweep):
    if cuda:
        deadline = time.monotonic() + 110
        env = h.configure()
    else:
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        env = {
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "deterministic": torch.are_deterministic_algorithms_enabled(),
            "allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        }
    device = "cuda" if cuda else "cpu"
    report = {
        "environment": env,
        "profile": public_profile,
        "complete": False,
        "errors": [],
        "cases": [],
        "fits": {},
    }
    for name, spec in public_profile.items():
        model = build(name)
        if cuda:
            if spec["seed"] == DEV[name]["seed"]:
                raise ValueError("CUDA calibration and evaluation seeds must differ")
            source = model
            dev = _on_device(source, DEV[name], device)
            model = deepcopy(source).to(device)

            def fit(name=name, model=model, dev=dev):
                baseline = [predict(model, dev[0], m) for m in ("B1", "B0", "R1")]
                return calibrate(name, *baseline), 3, 0

            config, discovery = h.discovery(fit)
            del fit, dev
            test = _on_device(source, spec, device)
            del source
            rows, config = observe(name, model, test, config)
            config["discovery"] = discovery
            try:
                time_cases(model, test[0], rows, config, sweep, deadline)
            except TimeoutError as error:
                report["errors"].append(str(error))
                report["cases"].extend(rows)
                return report
        else:
            test = _on_device(model, spec, device)
            rows, config = observe(name, model, test)
        report["fits"][name] = config
        report["cases"].extend(rows)
        del model, test
    report["complete"] = True
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["functional", "cuda"])
    parser.add_argument("pack", nargs="?", type=Path)
    parser.add_argument("--output", type=Path, default=Path("raw.json"))
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="small CPU functional batches at full model width",
    )
    args = parser.parse_args()
    cuda = args.mode == "cuda"
    profile = PROFILE if cuda else DEV
    if args.smoke:
        if cuda or args.pack:
            parser.error("--smoke is for functional mode without a pack")
        profile = {
            name: {"n": n, "seed": 13, "hard": 1.0}
            for name, n in (("G1", 96), ("G2", 16))
        }
    if args.pack:
        profile = torch.load(args.pack, weights_only=True)
    torch.set_num_threads(1 if cuda else 3)
    start = time.monotonic()
    report = suite(profile, cuda, args.sweep)
    if cuda:
        report["elapsed_s"] = time.monotonic() - start
    args.output.write_text(json.dumps(report, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

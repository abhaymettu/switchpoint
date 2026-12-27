"""One BF16 GPU, public development probes and a separately locked model pack.

The synthetic gates are different interventions. Whole-row replay covers retrieval and sequence.
The G1/G2 gate is the manual reference, separate from automatic search.
The smoke path uses CPU, reduced synthetic shapes and no CUDA timers.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
import traceback
from copy import deepcopy
from pathlib import Path

import torch

from switchpoint import autocast_problem
from workloads.baselines import changed
from . import cuda_harness as timer
from . import cuda_scale as scale
from .cold_scale import fit, predict, profile
from .compare import fit_selective, selective
from .cuda_dev import restore


def record(calls, measure, costs):
    rows, times = {}, {}
    ref, _ = calls["B1"]()
    base, _ = calls["B0"]()
    flips = changed(ref, base)
    for method, call in calls.items():
        pred, event = call()
        wrong = changed(ref, pred)
        rows[method] = {
            "decisions": pred.tolist(),
            "flips": int(wrong.sum()),
            "cost": float(costs(pred).sum()),
            "fixed": int((flips & ~wrong).sum()),
            "regressions": int((~flips & wrong).sum()),
            "triggers": event.tolist() if event is not None else None,
        }
        if measure:
            times[method] = measure(lambda i: call()[0])
        if not torch.equal(call()[0], pred):
            raise RuntimeError(f"Unstable decisions for {method}")
    timer.compare(times)
    return {"results": rows, "timings": times}


def whole_row(name, data, device, measure):
    cases = [restore(name, data[name, split]) for split in ("discovery", "controls")]
    a, b = cases

    # Preserve a precommitted CPU gate as a transfer test if device calibration
    # has no flips or cannot validate a selective gate on this backend.
    def discover():
        p = autocast_problem(
            a.model, a.example_inputs, a.decision_fn, examples=[b.example_inputs]
        )
        plan = p.solve()
        return plan, plan.fit_gate(sync_mode="dynamic")

    cpu, witness = discover()
    for case in cases:
        case.model.to(device)
        case.example_inputs = tuple(x.to(device) for x in case.example_inputs)
        case.ids = case.ids.to(device)
        case.context = tuple(x.to(device) for x in case.context)
    plan, gate = discover() if device == "cuda" else (cpu, witness)
    p = plan.problem
    config = gate.config or witness.config
    if not config:
        raise RuntimeError(f"No validated gate on device or CPU: {gate.reason}")
    runtime = p.graph.gate(a.decision_fn, config)
    head = p.graph.compile([p.graph.endpoint])
    r2 = fit_selective(cases)
    result = {
        "gate": config,
        "gate_origin": device if gate.config else "cpu-transfer",
        "gate_reason": gate.reason,
        "mask": plan.promoted,
        "discovery_forwards": p.forwards,
        "R2": r2,
    }
    for split, case in zip(("discovery", "controls"), cases):
        args = case.example_inputs

        def run(program, enabled=True):
            with p.amp(enabled):
                return case.decision_fn(program(*args)), None

        def gated():
            with p.amp():
                output, event = runtime.run(*args)
                return case.decision_fn(output), event

        calls = {
            "B1": lambda: run(case.model, False),
            "B0": lambda: run(case.model),
            "R1": lambda: run(head),
            "R2": lambda: selective(case, r2["tau"])[:2],
            "SP-static": lambda: run(plan.program),
            "SP-gated": gated,
        }
        result[split] = record(
            calls, measure, lambda pred: case.costs(pred, case.context)
        )
        result[split]["ids"] = case.ids.tolist()
    return result


def stress(name, device, measure, small=False):
    source = scale.build(name, 128, 512) if small else scale.build(name)
    dev, test = dict(scale.DEV[name]), dict(scale.PROFILE[name])
    if small:
        dev.update(n=64)
        test.update(n=32)
    model = deepcopy(source).to(device)
    args, *_ = scale._on_device(source, dev, device)
    plan, discovery = fit(model, args)
    ordinary = [scale.predict(model, args, m) for m in ("B1", "B0", "R1")]
    config = scale.calibrate(name, *ordinary)
    args, target, _ = scale._on_device(source, test, device)
    fixed = "SP-static" if name == "G1" else "read"

    def reference(method):
        out = scale.predict(model, args, method, config["thresholds"].get(method))
        return out.decision, out.triggered

    calls = {
        m: (lambda m=m: reference(m)) for m in ("B1", "B0", "R1", "R2", "SP-gated")
    }
    calls["manual-sparse"] = lambda: reference(fixed)
    calls["SP-static"] = lambda: (predict(plan.program, args), None)
    result = record(calls, measure, lambda pred: pred.ne(target))
    result.update(
        auto=discovery,
        manual_sparse=fixed,
        manual_gate=config,
        calibration=dev,
        probe=test,
        target=target.tolist(),
    )
    for m in ("B0", "SP-static", "manual-sparse", "SP-gated"):
        result["results"][m]["work"] = profile(lambda: calls[m]()[0])
    return result


@torch.inference_mode()
def synthetic(data, out, smoke=False):
    device = "cpu" if smoke else "cuda"
    env = {"mock": True} if smoke else timer.configure()
    measure = None if smoke else timer.measure
    report = {"device": device, "env": env, "cases": {}, "errors": {}}
    for name in ("retrieval", "sequence", "G1", "G2"):
        start = time.monotonic()
        try:
            report["cases"][name] = (
                stress(name, device, measure, small=smoke)
                if name.startswith("G")
                else whole_row(name, data, device, measure)
            )
            report["cases"][name]["wall_s"] = time.monotonic() - start
        except Exception:
            report["errors"][name] = traceback.format_exc()
        out.write_text(json.dumps(report, allow_nan=False))
        print(name, "error" if name in report["errors"] else "done", flush=True)
        gc.collect()
    return not report["errors"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pack", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    data = torch.load(args.pack, map_location="cpu", weights_only=True)
    if not synthetic(data, args.output, args.smoke):
        raise SystemExit("Incomplete synthetic measurement")

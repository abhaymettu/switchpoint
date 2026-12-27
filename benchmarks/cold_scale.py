"""Discover native AMP repairs from intact G1/G2 requests, without stage hints."""

from __future__ import annotations

import time

import torch
from torch.utils.flop_counter import FlopCounterMode

from switchpoint import autocast_problem

from .cuda_scale import Gemms


def decision(logits):
    return logits.argmax(-1)


def fit(model, inputs):
    if inputs[0].is_cuda:
        torch.cuda.synchronize()
    started = time.perf_counter()
    problem = autocast_problem(model, inputs, decision)
    plan = problem.solve()
    if inputs[0].is_cuda:
        torch.cuda.synchronize()
    return plan, {
        "wall_s": time.perf_counter() - started,
        "backend": type(problem).__name__,
        "fallback": getattr(problem, "fallback_reason", None),
        "sites": problem.graph.names,
        "forwards": problem.forwards,
        "backwards": 0,
        "calibration_flips": int(problem.cases[0].changed.sum()),
        "promoted": plan.promoted,
        "minimality": plan.minimality,
        "trials": plan.trials,
    }


def profile(call):
    """Check counted arithmetic below AMP against the actual GEMM shapes and dtypes."""
    observer = Gemms()
    with observer, FlopCounterMode(display=False) as counter:
        decision = call()
    flop = counter.get_total_flops()
    if not flop or flop != sum(g["flops"] for g in observer.records):
        raise RuntimeError("Incomplete GEMM accounting")
    high = sum(g["flops"] for g in observer.records if g["dtype"] == "torch.float32")
    if not torch.equal(decision, call()):
        raise RuntimeError("Instrumentation changed a decision")
    return {
        "gemms": observer.records,
        "flops": flop,
        "fp32_flops": high,
        "fp32_pct": 100 * high / flop,
    }


def predict(program, args, amp=True):
    with torch.autocast(args[0].device.type, dtype=torch.bfloat16, enabled=amp):
        logits = program(*args)
    return decision(logits)

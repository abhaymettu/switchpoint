"""Timing and memory are measured separately, outside the search loop."""

from __future__ import annotations

import math
import statistics
import time
from itertools import accumulate

import torch

from .graph import as_args, same, tensors
from .runtime import Gate
from .solver import sync


@torch.inference_mode()
def latency(program, inputs, *, repeats=21, warmup=5):
    """Synchronized wall time per call across a fixed input sequence."""
    if not inputs or repeats < 1:
        raise ValueError("latency needs inputs and positive repeats")
    devices = {t.device for t in tensors(inputs) if t.is_cuda}

    def batch():
        for args in inputs:
            program(*args)
        for device in devices:
            torch.cuda.synchronize(device)

    for _ in range(warmup):
        batch()
    sync(inputs)
    samples = []
    for _ in range(repeats):
        start = time.perf_counter_ns()
        batch()
        samples.append((time.perf_counter_ns() - start) / (1000 * len(inputs)))
    return {
        "median_us": statistics.median(samples),
        "p90_us": sorted(samples)[math.ceil(0.9 * repeats) - 1],
        "samples_us": samples,
    }


@torch.inference_mode()
def peak_bytes(program, args):
    """Peak incremental allocations for one call. Inputs and resident weights excluded."""
    devices = {x.device for x in tensors(args) if x.is_cuda}
    if devices:
        if len(devices) != 1:
            raise ValueError("peak_bytes expects one CUDA device")
        device = next(iter(devices))
        sync(args)
        torch.cuda.reset_peak_memory_stats(device)
        before = torch.cuda.memory_allocated(device)
        result = program(*args)
        sync(args)
        return torch.cuda.max_memory_allocated(device) - before
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU], profile_memory=True
    ) as profile:
        result = program(*args)
    # Kineto memory deltas are allocator events, excluding Python objects and external workspace.
    events = profile.profiler.kineto_results.events()
    del result
    changes = sorted(
        (e.start_ns(), i, e.nbytes())
        for i, e in enumerate(events)
        if e.name() == "[memory]"
    )
    return max(accumulate((v for _, _, v in changes), initial=0))


def weight_bytes(program):
    storages = {
        v.untyped_storage().data_ptr(): v.untyped_storage().nbytes()
        for v in (*program.parameters(), *program.buffers())
    }
    return sum(storages.values())


def flop_counts(graph, promoted, *, replayed=(), trigger_rate=0.0):
    """Count recognized FLOPs on the discovery shape. Never silently label unknown work free."""

    def total(names):
        return sum(graph.sites[n].flops or 0 for n in names)

    base = total(graph.names)
    high = total(promoted)
    return {
        "known_flops": base,
        "unknown_sites": [s.name for s in graph.sites.values() if s.flops is None],
        "promoted_flops": high,
        "promoted_fraction": high / base if base else None,
        "extra_replay_fraction": total(replayed) * trigger_rate / base
        if base
        else None,
    }


@torch.inference_mode()
def benchmark(plan, *, repeats=21, warmup=5, memory=True):
    """Benchmark decision-free inference. A gate's trigger and replay are part of inference."""
    problem = plan.problem
    args = [c.args for c in problem.cases]
    rate = sum(plan.triggered) / len(args)
    replayed = getattr(plan.runtime, "replayed_sites", ())
    result = plan.report()
    result.update(latency(plan.program, args, warmup=warmup, repeats=repeats))
    result.update(
        flop_counts(problem.graph, plan.promoted, replayed=replayed, trigger_rate=rate)
    )
    if isinstance(plan.runtime, Gate) and result["promoted_fraction"] is not None:
        result["promoted_fraction"] *= rate
    result["resident_weight_bytes"] = weight_bytes(plan.program)
    if memory:
        result["peak_incremental_bytes"] = max(
            peak_bytes(plan.program, a) for a in args
        )
    return result


def break_even(fast_us, monitor_us, replay_us, rival_us):
    """Strict upper bound on trigger probability. A nonpositive value rules out a win."""
    if replay_us <= 0:
        raise ValueError("replay cost must be positive")
    return (rival_us - fast_us - monitor_us) / replay_us


@torch.inference_mode()
def evaluate_gate(problem, gate, examples, *, repeats=21, warmup=5):
    """Score an already frozen policy against fresh oracles, without precision search."""
    inputs = [as_args(x) for x in examples]
    g = problem.graph
    fast = g.build((), inspect=True)
    ref = g.build(g.names, inspect=True)
    rows = []
    for args in inputs:
        correct = problem.decision_fn(ref(*args)[1])
        low = problem.decision_fn(fast(*args)[1])
        run = gate.run(*args)
        flipped = not same(low, correct)
        rows.append(
            {
                "flip": flipped,
                "trigger": run.triggered,
                "correct": same(problem.decision_fn(run.observed), correct),
            }
        )
    return {
        "rows": rows,
        "triggers": sum(r["trigger"] for r in rows),
        "misses": sum(r["flip"] and not r["trigger"] for r in rows),
        "false_triggers": sum(not r["flip"] and r["trigger"] for r in rows),
        "errors": sum(not r["correct"] for r in rows),
        **latency(gate, inputs, repeats=repeats, warmup=warmup),
    }

"""CUDA-only measurement primitives. Supply a complete inference callable, including its decision."""

from __future__ import annotations

import importlib.metadata
import math
import os
import platform
import random
import statistics
import subprocess
import time
from contextlib import contextmanager

import torch


def configure():
    """Call before initializing CUDA. Keep environment overrides out of the oracle."""
    if torch.cuda.is_initialized():
        raise RuntimeError("configure in a fresh process before initializing CUDA")
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    os.environ.pop("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", None)
    os.environ.pop("NVIDIA_TF32_OVERRIDE", None)
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        raise RuntimeError("A CUDA GPU with native BF16 is required")
    torch.cuda.set_device(0)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    versions = {}
    for lib in ("nvidia-cublas", "nvidia-cuda-runtime", "nvidia-cudnn"):
        for tag in ("-cu" + torch.version.cuda.split(".")[0], ""):
            try:
                versions[lib] = importlib.metadata.version(lib + tag)
                break
            except importlib.metadata.PackageNotFoundError:
                versions[lib] = None
    return {
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "packages": versions,
        "gpu": torch.cuda.get_device_name(0),
        "capability": torch.cuda.get_device_capability(0),
        "driver": subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                "0",
                "--query-gpu=driver_version",
                "--format=csv,noheader",
            ],
            text=True,
        ).strip(),
        "workspace": os.environ["CUBLAS_WORKSPACE_CONFIG"],
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        "matmul": {
            k: getattr(torch.backends.cuda.matmul, k)
            for k in (
                "allow_tf32",
                "allow_bf16_reduced_precision_reduction",
                "allow_fp16_reduced_precision_reduction",
            )
        },
    }


@contextmanager
def tf32(enabled):
    previous = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = enabled
        if torch.backends.cuda.matmul.allow_tf32 != enabled:
            raise RuntimeError("matmul TF32 setting not honored")
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous


def percentile(values, q):
    values = sorted(values)
    i = (len(values) - 1) * q
    lo = math.floor(i)
    return values[lo] + (values[math.ceil(i)] - values[lo]) * (i - lo)


def summarize(samples):
    return {
        "p50_ms": statistics.median(samples),
        "p95_ms": percentile(samples, 0.95),
        "iqr_ms": percentile(samples, 0.75) - percentile(samples, 0.25),
        "mean_ms": statistics.mean(samples),
        "samples_ms": samples,
    }


def compare(rows):
    """Mutate timing records for the same dtype, batch, device, and inputs."""
    for row in rows.values():
        row["overhead_vs_B0_pct"] = (
            100 * (row["p50_ms"] / rows["B0"]["p50_ms"] - 1) if "B0" in rows else None
        )
        row["speedup_vs_B1"] = (
            rows["B1"]["p50_ms"] / row["p50_ms"] if "B1" in rows else None
        )
        for base in ("B0", "B1"):
            if base in rows:
                row[f"peak_delta_vs_{base}_mib"] = (
                    row["peak_mib"] - rows[base]["peak_mib"]
                )


def measure(fn, *, warmup=20, iterations=100):
    """fn(index) runs one request on the current stream. Prepare inputs outside."""
    if warmup < 20 or iterations < 100:
        raise ValueError("need >=20 warmups and >=100 samples")
    if not torch.cuda.is_available():
        raise RuntimeError("timing requires CUDA")
    events = [
        (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        for _ in range(iterations)
    ]
    for i in range(warmup):
        fn(i % iterations)
    # Initialize event handles outside the measured region.
    for start, stop in events:
        start.record()
        stop.record()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    resident = torch.cuda.memory_allocated()
    for i, (start, stop) in enumerate(events):
        start.record()
        fn(i)
        stop.record()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()
    return dict(
        summarize([a.elapsed_time(b) for a, b in events]),
        warmup=warmup,
        iterations=iterations,
        peak_mib=peak / 2**20,
        resident_mib=resident / 2**20,
        transient_mib=(peak - resident) / 2**20,
    )


def discovery(fn):
    """fn() performs search and returns (result, forward_passes, backward_passes)."""
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    result, forwards, backwards = fn()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    return result, {
        "wall_s": elapsed,
        "forward_passes": forwards,
        "backward_passes": backwards,
        "peak_mib": torch.cuda.max_memory_allocated() / 2**20,
    }


def gate_schedules(n):
    """None preserves the natural gate. Other settings override only its final branch."""
    if n < 100 or n % 100:
        raise ValueError(
            "use whole multiples of 100 to realize exact trigger fractions"
        )
    yield "empirical", [None] * n
    for pct in (0, 100, 1, 5, 10, 25):
        k = n * pct // 100
        schedule = [True] * k + [False] * (n - k)
        random.Random(42).shuffle(schedule)
        yield f"forced_{pct}", schedule


def measure_gate(fn, *, iterations=100):
    """fn(i, force) must run the check even when forced, returning (output, did_trigger).

    Trigger telemetry is read in a separate replay to avoid a host sync in timed work.
    Use fixed-shape batches in a repeatable order. One trigger means one request.
    """
    results = {}
    for key, schedule in gate_schedules(iterations):

        def request(i, schedule=schedule):
            return fn(i, schedule[i])

        results[key] = measure(request, iterations=iterations)
        flags = [bool(request(i)[1]) for i in range(iterations)]
        if key != "empirical" and flags != schedule:
            raise ValueError("forced path not honored")
        results[key].update(trigger_rate=sum(flags) / iterations, triggered=flags)
    return results


def footprint(model, run, promoted):
    """Count FLOPs inside non-overlapping top-level stages, including repeated calls."""
    from torch.utils.flop_counter import FlopCounterMode

    counter = FlopCounterMode(display=False)
    stages = dict(model.named_children())
    counts = dict.fromkeys(stages, 0)
    starts = {}
    hooks = []

    def before(name):
        def hook(*_):
            starts[name] = counter.get_total_flops()

        return hook

    def after(name):
        def hook(*_):
            counts[name] += counter.get_total_flops() - starts.pop(name)

        return hook

    try:
        for name, module in stages.items():
            hooks.extend(
                [
                    module.register_forward_pre_hook(before(name)),
                    module.register_forward_hook(after(name)),
                ]
            )
        with counter:
            run()
        total = counter.get_total_flops()
        missing = [name for name, count in counts.items() if not count]
        share = (
            None
            if missing or not total
            else 100 * sum(counts[n] for n in promoted) / total
        )
        return {
            "counted_flops": total,
            "stage_flops": counts,
            "uncounted_stages": missing,
            "promoted_flop_pct": share,
        }
    finally:
        for hook in hooks:
            hook.remove()


def wilson(matches, n):
    z = statistics.NormalDist().inv_cdf(0.975)
    p = matches / n
    d = 1 + z * z / n
    center = (p + z * z / (2 * n)) / d
    radius = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, center - radius), min(1.0, center + radius)]


def fidelity(reference, decisions, costs, baseline_costs):
    changed = (reference != decisions).reshape(len(reference), -1).any(1)
    n = len(changed)
    matches = n - int(changed.sum())
    row = {
        "matches": matches,
        "n": n,
        "agreement_pct": 100 * matches / n,
        "wilson95": wilson(matches, n),
        "changed": changed.tolist(),
        "decisions": decisions.tolist(),
        "costs": costs.tolist(),
    }
    metrics = {"harm": costs}
    if baseline_costs is not None:
        metrics["harm_recovered"] = baseline_costs - costs
    for key, tensor in metrics.items():
        values = tensor.tolist()
        row[key] = {
            "mean": statistics.mean(values),
            "p95": percentile(values, 0.95),
            "max": max(values),
            "min": min(values),
        }
    return row

"""Measure decisions separately from generation, model copying and cost evaluation."""

import argparse
import csv
import json
import platform
import resource
import statistics
import time
import tracemalloc
from pathlib import Path

import torch

from . import NAMES, SPLITS, load
from .baselines import MODES, changed, promote


def place(case, device):
    case.model.to(device)
    case.example_inputs = tuple(t.to(device) for t in case.example_inputs)
    case.context = tuple(t.to(device) for t in case.context)
    case.ids = case.ids.to(device)
    return case


@torch.inference_mode()
def measure(case, mode, repeats):
    model = promote(case.model, "head") if mode == "head_fp32" else case.model
    device = case.ids.device.type

    def run():
        with torch.autocast(device, dtype=torch.bfloat16, enabled=mode != "fp32"):
            return case.decision_fn(model(*case.example_inputs))

    def sync():
        if device == "cuda":
            torch.cuda.synchronize()

    for _ in range(2):
        run()
    sync()
    times = []
    for _ in range(repeats):
        start = time.perf_counter_ns()
        run()
        sync()
        times.append((time.perf_counter_ns() - start) / 1e6)

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    tracemalloc.start()
    try:
        decision = run()
        sync()
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()

    stats = {
        "batch_ms": times,
        "median_ms": statistics.median(times),
        "python_peak_bytes": peak,
        "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated()
        if device == "cuda"
        else None,
    }
    return decision, stats


def record(case, split, repeats, writer):
    decisions, costs, stats = {}, {}, {}
    for mode in MODES:
        decisions[mode], stats[mode] = measure(case, mode, repeats)
        costs[mode] = case.costs(decisions[mode], case.context)
    low_flips = changed(decisions["fp32"], decisions["bf16"])
    for mode in MODES:
        mismatch = changed(decisions["fp32"], decisions[mode])
        delta = costs[mode] - costs["fp32"]
        stats[mode].update(
            flips=int(mismatch.sum()),
            fraction=float(mismatch.double().mean()),
            harmed=int((delta > 0).sum()),
            improved=int((delta < 0).sum()),
            new_mismatches_vs_bf16=int((mismatch & ~low_flips).sum()),
            restored_vs_bf16=int((~mismatch & low_flips).sum()),
            total_cost=float(costs[mode].sum()),
            mean_cost=float(costs[mode].mean()),
            positive_delta=float(delta.clamp_min(0).sum()),
            worst_increase=float(delta.max().clamp_min(0)),
        )

    columns = [
        case.ids.tolist(),
        list(zip(*(t.tolist() for t in case.context), strict=True)),
    ]
    for mode in MODES:
        columns.extend((decisions[mode].tolist(), costs[mode].tolist()))
    for row in zip(*columns, strict=True):
        writer.writerow([case.name, split, *[json.dumps(x) for x in row]])
    return {"size": len(case.ids), "unit": case.unit, "modes": stats}


def benchmark(destination, device, repeats):
    torch.set_num_threads(1)
    if device == "cuda":
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(
            including_emulation=False
        ):
            raise RuntimeError("benchmark requires native BF16 CUDA support")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    destination.mkdir(parents=True, exist_ok=True)
    data = {
        "torch": torch.__version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "device": device,
        "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
        "threads": torch.get_num_threads(),
        "results": {},
    }
    with (destination / "decisions.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        columns = ["workload", "split", "id", "context"]
        for mode in MODES:
            columns.extend((mode, mode + "_cost"))
        writer.writerow(columns)
        for name in NAMES:
            data["results"][name] = {}
            for split in SPLITS:
                case = place(load(name, split), device)
                result = record(case, split, repeats, writer)
                data["results"][name][split] = result
                print(
                    name,
                    split,
                    [result["modes"][m]["flips"] for m in MODES],
                    flush=True,
                )
                del case
    data["process_peak_rss_bytes"] = resource.getrusage(
        resource.RUSAGE_SELF
    ).ru_maxrss * (1 if platform.system() == "Darwin" else 1024)
    (destination / "measurements.json").write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    benchmark(args.destination, args.device, args.repeats)

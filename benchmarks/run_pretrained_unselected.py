"""Replay the entire locked pack on CPU or CUDA. See workloads/pretrained_unselected.md."""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import importlib.util
import json
import math
import os
import platform
import resource
import signal
import statistics
import sys
import time
import traceback
from contextlib import nullcontext
from importlib.metadata import version
from pathlib import Path

import torch

from workloads.pretrained_unselected import (
    LOCK,
    POLICIES,
    WIDTH,
    Ordinary,
    load,
    prepare,
)

SNAPSHOT_ID = "frozen-explicit"
SOURCE_HASH = "beb79e434c4ed8b192bdca2be5a7ba25d898d9c15febf2a02a3ea318e34a40a1"
SPLITS = ("S1", "S2", "S3", "S4")


def source_hash(package):
    h = hashlib.sha256()
    for file in sorted(package.rglob("*.py")):
        h.update(
            file.relative_to(package).as_posix().encode()
            + b"\0"
            + file.read_bytes()
            + b"\0"
        )
    return h.hexdigest()


def snapshot(src, *, label=SNAPSHOT_ID, digest=SOURCE_HASH):
    """Load a historical engine only after verifying its pinned source."""
    package = src / "switchpoint"
    if source_hash(package) != digest:
        raise ValueError(f"Expected frozen src/ ({label}, sha256 {digest[:12]})")
    return load_engine(package, digest, label)


def current_engine():
    """Identify the checkout by its contents, even in a source-only archive."""
    package = Path(__file__).resolve().parents[1] / "src" / "switchpoint"
    return load_engine(package, source_hash(package), None)


def load_engine(package, digest, commit):
    spec = importlib.util.spec_from_file_location(
        "_snapshot_" + digest, package / "__init__.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    module.source_hash = digest
    module.source_commit = commit
    return module


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def high_water():
    # Linux ru_maxrss is KiB. A process high water mark, not a per-op allocation.
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def rss():
    statm = Path("/proc/self/statm").read_text().split()
    return int(statm[1]) * os.sysconf("SC_PAGE_SIZE") / 2**20


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


def deadline(*_):
    raise TimeoutError("Discovery exceeded the preregistered 180 seconds")


def decision(scores):
    return scores.argmax(-1)


def discover(work, frozen, device):
    """Use the first request of each discovery split, irrespective of disagreements."""
    a, b = [
        next(batch.inputs for batch in work.batches if batch.split == split)
        for split in ("S1", "S2")
    ]
    report = {
        "commit": getattr(frozen, "source_commit", None),
        "calibration_rows": len(a[0]) + len(b[0]),
    }
    runners = {}
    sync(device)
    started = time.perf_counter()
    try:
        traced = torch.fx.symbolic_trace(work.module)
        report["fx_nodes"] = len(list(traced.graph.nodes))
        del traced
    except Exception:  # noqa: BLE001 - preserve the full failed case in the audit
        report["fx_failure"] = traceback.format_exc()
    report["fx_s"] = time.perf_counter() - started
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    else:
        old = signal.signal(signal.SIGALRM, deadline)
        signal.alarm(180)
    started = time.perf_counter()
    try:
        problem = frozen.Problem(
            work.module,
            a,
            decision,
            examples=(b,),
            fast_dtype=torch.bfloat16,
            reference_dtype=torch.float32,
        )
        runners["explicit_fast"] = problem.compile(())
        plan = problem.solve("switchpoint_targeted")
        report["plan"] = plan.report()
        runners["explicit"] = plan.program
    except Exception:  # noqa: BLE001 - preserve the full failed case in the audit
        report["solver_failure"] = traceback.format_exc()
    finally:
        if device == "cpu":
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old)
        else:
            sync(device)
            report["cuda_peak_mib"] = torch.cuda.max_memory_allocated() / 2**20
        report["solve_wall_s"] = time.perf_counter() - started
        report["process_hwm_mib"] = high_water()
    return report, runners


def flops(work):
    """One separate FP32 shape audit. Requests are fixed shapes within each workload."""
    from torch.utils.flop_counter import FlopCounterMode

    first = work.batches[0].inputs
    head = work.module.get_submodule(work.head)
    with FlopCounterMode(display=False) as counter:
        work.module(*first)
    return {
        "counted_per_request": counter.get_total_flops(),
        "head_per_row": 2 * head.in_features * head.out_features,
        "operators": {
            str(k): v for k, v in counter.get_flop_counts()["Global"].items()
        },
    }


def footprint(policy, n, triggers, request_size, counts):
    """Promotion share by arithmetic work, including extra FLOPs of conditional replay."""
    per_row = counts["counted_per_request"] / request_size
    base = per_row * n
    extra = 0
    if policy == "R3":
        extra = per_row * triggers
    elif policy == "R2":
        extra = counts["head_per_row"] * triggers
    fp32 = {
        "B1": base,
        "R1": counts["head_per_row"] * n,
        "R2": extra,
        "R3": extra,
        "B0": 0,
        "F16": 0,
    }.get(policy)
    if fp32 is None or base == 0:
        return None
    return {
        "promoted_pct": 100 * fp32 / (base + extra),
        "extra_pct": 100 * extra / base,
        "promoted_flops": fp32,
        "counted_flops": base + extra,
    }


def execute(work, policy, func, device, cuda, rows, stats):
    """Time inference through argmax. Score and copy to host outside request timing."""

    def invoke(batch):
        scores, replay = func(*batch.inputs)
        return decision(scores), scores, replay

    stats["rss_before_mib"] = rss()
    sync(device)
    start = time.perf_counter()
    invoke(work.batches[0])
    sync(device)
    stats["warmup_s"] = time.perf_counter() - start
    stats["requests"] = timings = []
    for batch in work.batches:
        start = time.perf_counter()
        pred, logits, replay = invoke(batch)
        sync(device)
        elapsed = time.perf_counter() - start
        if (
            logits.ndim != 2
            or len(pred) != len(batch.labels)
            or not torch.isfinite(logits).all()
        ):
            raise ValueError(f"Invalid output at {batch.split}, offset {batch.offset}")
        fired = set(replay.tolist()) if replay is not None else set()
        timings.append(
            {
                "offset": batch.offset,
                "split": batch.split,
                "ms": 1000 * elapsed,
                "replay_rows": len(fired),
                "dtype": str(logits.dtype),
            }
        )
        for j, value in enumerate(pred.tolist()):
            row = rows[batch.offset + j]
            row[policy] = value
            if policy in ("R2", "R3"):
                row[policy + "_gate"] = int(j in fired)
        del logits, pred, replay
    stats["rss_after_mib"] = rss()
    stats["process_hwm_mib"] = high_water()
    if cuda:
        held = [b for b in work.batches if b.split in ("S3", "S4")]
        stats["cuda"] = cuda.measure(lambda i: invoke(held[i % len(held)]))


def wilson(k, n):
    z = 1.959963984540054
    center = k + z * z / 2
    radius = z * math.sqrt(k * (n - k) / n + z * z / 4)
    return [
        max(0.0, (center - radius) / (n + z * z)),
        min(1.0, (center + radius) / (n + z * z)),
    ]


def scores(rows, policy):
    """All counts conditional on actual paired observations, never fill missing as success."""
    paired = [
        (r["label"], r["B1"], r["B0"], r[policy])
        for r in rows
        if all(p in r for p in ("B1", "B0", policy))
    ]
    n = len(paired)
    if not n:
        return {"expected": len(rows), "paired": 0}
    result = {
        "expected": len(rows),
        "paired": n,
        "misses": sum(p != y for y, a, b, p in paired),
        "flips": sum(p != a for y, a, b, p in paired),
        "harm": sum(a == y and p != y for y, a, b, p in paired),
        "gains": sum(a != y and p == y for y, a, b, p in paired),
        "neutral": sum(y != a and y != p and p != a for y, a, b, p in paired),
        "repaired": sum(a != b and p == a for y, a, b, p in paired),
        "regressions": sum(a == b and p != a for y, a, b, p in paired),
        "lost_correct_B0": sum(b == y and p != y for y, a, b, p in paired),
        "gained_vs_B0": sum(b != y and p == y for y, a, b, p in paired),
    }
    result["net_misses"] = result["harm"] - result["gains"]
    for key in ("flips", "harm"):
        result[key + "_wilson95"] = wilson(result[key], n)
    return result


def summarize(rows, policies, counts, request_size):
    summary = {}
    for group, splits in [
        *((s, [s]) for s in SPLITS),
        ("dev", SPLITS[:2]),
        ("heldout", SPLITS[2:]),
        ("all", SPLITS),
    ]:
        block = [row for row in rows if row["split"] in splits]
        summary[group] = {}
        for name, stats in policies.items():
            topic = scores(block, name)
            batches = [r for r in stats.get("requests", []) if r["split"] in splits]
            if batches:
                ms = [b["ms"] for b in batches]
                triggers = sum(b["replay_rows"] for b in batches)
                topic.update(
                    requests=len(ms),
                    s=sum(ms) / 1000,
                    p50_ms=statistics.median(ms),
                    p95_ms=sorted(ms)[math.ceil(0.95 * len(ms)) - 1],
                    replayed=triggers,
                    work=footprint(
                        name, len(ms) * request_size, triggers, request_size, counts
                    ),
                )
            summary[group][name] = topic
    return summary


@torch.no_grad()
def evaluate(name, cache, folder, frozen, device, cuda, discovery=discover):
    start = time.perf_counter()
    work = load(name, cache, device)
    sync(device)
    info = {
        "load_s": time.perf_counter() - start,
        "parameters": sum(x.numel() for x in work.module.parameters()),
        "after_load_mib": rss(),
    }
    rows = [
        {
            "split": b.split,
            "offset": b.offset + j,
            "row": i,
            "label": b.labels[j],
            "digest": b.digests[j],
        }
        for b in work.batches
        for j, i in enumerate(b.indices)
    ]
    info["duplicate_inputs"] = len(rows) - len({r["digest"] for r in rows})
    info["shared_inputs"] = len(
        {r["digest"] for r in rows if r["split"] in SPLITS[:2]}
        & {r["digest"] for r in rows if r["split"] in SPLITS[2:]}
    )
    info["discovery"], plans = discovery(work, frozen, device)
    write(folder / "discovery.json", info)
    t = time.perf_counter()
    info["flops"] = flops(work)
    sync(device)
    info["profile_s"] = time.perf_counter() - t
    info["policies"] = policies = {}
    for policy in (*POLICIES, *plans):
        print(f"{name} {policy}", flush=True)
        logfile = folder / f"{policy}.json"
        t = time.perf_counter()
        policies[policy] = stats = {}
        try:
            if policy in plans:
                manager = nullcontext(
                    lambda *args, plan=plans[policy]: (plan(*args), None)
                )
            else:
                manager = Ordinary(work, policy)
            with manager as fn:
                execute(work, policy, fn, device, cuda, rows, stats)
        except Exception:  # noqa: BLE001 - preserve the full failed case in the audit
            stats["failure"] = traceback.format_exc()
        stats["wall_s"] = time.perf_counter() - t
        write(logfile, stats)
        with (folder / "outcomes.csv").open("w", newline="") as f:
            out = csv.DictWriter(
                f, fieldnames=list(dict.fromkeys(k for r in rows for k in r))
            )
            out.writeheader()
            out.writerows(rows)
    info["summary"] = summarize(
        rows, policies, info["flops"], len(work.batches[0].indices)
    )
    info["wall_s"] = time.perf_counter() - start
    info["process_hwm_mib"] = high_water()
    write(folder / "results.json", info)
    return {
        "heldout": info["summary"]["heldout"],
        "solver_supported": "explicit" in plans or "SP" in plans,
        "errors": [p for p, details in policies.items() if "failure" in details],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    engine = parser.add_mutually_exclusive_group(required=True)
    engine.add_argument(
        "--current", action="store_true", help="Use this checkout's src/switchpoint"
    )
    engine.add_argument(
        "--frozen-src",
        type=Path,
        help="Verify and use a historical src/ tree for the selected solver",
    )
    parser.add_argument("--offline", action="store_true")
    parser.add_argument(
        "--native",
        action="store_true",
        help="Use native AMP instead of explicit casts",
    )
    args = parser.parse_args()
    label, digest, discovery = SNAPSHOT_ID, SOURCE_HASH, discover
    if args.native:
        from . import cold_pretrained as arm

        label, digest, discovery = arm.SNAPSHOT_ID, arm.SOURCE_HASH, arm.discover
    started = time.perf_counter()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    cuda = None
    run = {
        "preregistration": LOCK,
        "device": args.device,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "versions": {
            lib: version(lib)
            for lib in (
                "torch",
                "torchvision",
                "transformers",
                "pyarrow",
                "pillow",
                "numpy",
                "tokenizers",
                "safetensors",
            )
        },
        "expected": {n: w * 4 for n, w in WIDTH.items()},
    }
    if args.device == "cuda":
        from benchmarks import cuda_harness as cuda

        run["cuda"] = cuda.configure()
    else:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.use_deterministic_algorithms(True)
    run.update(
        matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
        cudnn_tf32=torch.backends.cudnn.allow_tf32,
        threads=torch.get_num_threads(),
        deterministic=torch.are_deterministic_algorithms_enabled(),
    )
    frozen = (
        current_engine()
        if args.current
        else snapshot(args.frozen_src, label=label, digest=digest)
    )
    run.update(
        frozen=frozen.source_commit,
        source_sha256=frozen.source_hash,
        solver="native" if args.native else "explicit",
    )
    prepare(args.cache, args.out / "files.jsonl", args.offline)
    run["setup_s"] = time.perf_counter() - started
    run["models"] = {}
    write(args.out / "run.json", run)
    for name in WIDTH:
        folder = args.out / name
        folder.mkdir()
        try:
            run["models"][name] = evaluate(
                name, args.cache, folder, frozen, args.device, cuda, discovery
            )
        except Exception:  # noqa: BLE001 - preserve the full failed case in the audit
            run["models"][name] = {"failure": traceback.format_exc()}
        gc.collect()
        if cuda:
            torch.cuda.empty_cache()
        run["wall_s"] = time.perf_counter() - started
        write(args.out / "run.json", run)
    if any(
        model.get("failure") or model.get("errors") for model in run["models"].values()
    ):
        raise SystemExit("One or more workloads incomplete, see run.json")


if __name__ == "__main__":
    main()

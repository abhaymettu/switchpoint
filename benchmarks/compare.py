"""Freeze on development rows, then score a separate fixed pass. CPU fidelity only."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import importlib.util
import json
import platform
import resource
import shutil
import subprocess
import sys
import time
from itertools import combinations
from pathlib import Path

import torch

import workloads as w
from switchpoint import AutocastGraph, AutocastProblem
from workloads.baselines import changed

from .cuda_harness import fidelity, footprint


def write(path, data):
    with path.open("x") as f:
        json.dump(data, f, allow_nan=False, sort_keys=True, separators=(",", ":"))
    path.chmod(0o444)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def import_file(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def row_hashes(inputs):
    def key(row):
        h = hashlib.sha256()
        for t in row:
            x = t.contiguous()
            h.update(str((x.dtype, x.shape)).encode())
            h.update(ctypes.string_at(x.data_ptr(), x.nbytes))
        return h.hexdigest()

    return [key(row) for row in zip(*inputs, strict=True)]


def blind(root, index=9831, *, fresh=False):
    search = import_file(root / "archive/search.py")
    model, gallery = search.build_index(index)
    ids = torch.arange(1024, 5121) if fresh else torch.arange(1024)
    query = search.queries(gallery, ids, 9999 if fresh else 384)
    return w.Case(
        "blind",
        model.eval().requires_grad_(False),
        (query,),
        (ids,),
        ids,
        search.nearest,
        w._miss,
        "misses",
    )


def amp(enabled=True):
    return torch.autocast("cpu", dtype=torch.bfloat16, enabled=enabled)


def top_gap(scores):
    first, second = scores.float().topk(2, dim=-1).values.unbind(-1)
    return (first - second).reshape(len(scores), -1).amin(1)


def selective(c, tau):
    """Du A. Keep the actual head inputs, including states of the greedy decoder."""
    gaps, events, cached = [], [], []

    def recompute(head, args, low, gap):
        gaps.append(gap)
        event = (gap < tau) | (tau == 0)
        events.append(event)
        rows = event.nonzero().flatten()
        if not rows.numel():
            return low
        with torch.autocast(c.ids.device.type, enabled=False):
            exact = head.forward(*(x[rows].float() for x in args))
            return low.float().index_copy(0, rows, exact)

    def capture(head, args, out):
        if c.name == "sequence":
            return recompute(head, args, out, top_gap(out))
        cached.append((args, out))

    hook = c.model.head.register_forward_hook(capture)
    try:
        with torch.autocast(c.ids.device.type, dtype=torch.bfloat16):
            y = c.model(*c.example_inputs)
    finally:
        hook.remove()
    # Task adapters for a masked ranking, signs, and feasibility comparisons.
    if c.name != "sequence":
        [(args, low)] = cached
        if c.name == "radio":
            y = recompute(c.model.head, args, low, y[:, :, 1].abs().float().amin(1))
        elif c.name == "braking":
            head = recompute(c.model.head, args, low, y.abs().amin(1))
            y = c.example_inputs[1][:, None] - head.squeeze(-1)
        else:
            scores, ids = y
            head = recompute(c.model.head, args, low, top_gap(scores))
            y = head.masked_fill(ids < 0, -torch.inf), ids
    return c.decision_fn(y), torch.stack(events, 1), torch.stack(gaps, 1)


def fit_selective(cases):
    # Test every distinct development threshold on the native trajectory and
    # unconditional recomputation. Re-run the entire rollout for each threshold.
    refs, candidates, trials = [], {0.0, 1e-30}, []
    calls = 0
    for c in cases:
        refs.append(c.decision_fn(c.model(*c.example_inputs)))
        _, events, gaps = selective(c, -1.0)
        candidates.update(
            torch.nextafter(gaps, torch.full_like(gaps, torch.inf)).flatten().tolist()
        )
        calls += int(events.any(0).sum())
    for tau in sorted(candidates):
        wrong, replayed, heads = [], 0, 0
        for c, ref in zip(cases, refs):
            pred, events, _ = selective(c, tau)
            wrong.append(int(changed(ref, pred).sum()))
            replayed += int(events.sum())
            heads += int(events.any(0).sum())
        calls += heads
        trials.append(
            {"tau": tau, "wrong": wrong, "replayed": replayed, "heads": heads}
        )
    best = min(
        trials, key=lambda t: (t["wrong"][1], t["wrong"][0], t["replayed"], t["tau"])
    )
    return {
        "tau": best["tau"],
        "trials": trials,
        "forwards": (2 + len(trials)) * len(cases),
        "head_replays": calls,
    }


def stats(start):
    return {
        "seconds": time.perf_counter() - start,
        "rss_high_water_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    }


def settle(plan, root):
    root.mkdir()
    path = plan.export_reproducer(root / "repro.py")
    return test_repro(path, root / "run.log")


def test_repro(path, log):
    start = time.perf_counter()
    result = subprocess.run(
        [sys.executable, "-I", str(path.resolve())],
        cwd=log.parent,
        capture_output=True,
        check=False,
        timeout=10,
    )
    elapsed = time.perf_counter() - start
    log.write_bytes(result.stdout + result.stderr)
    result.check_returncode()
    return {
        "seconds": elapsed,
        "status": result.returncode,
        "sha256": digest(path),
        "output": result.stdout.decode().splitlines()[-1],
    }


def discover(cases, root):
    a = cases[0]
    config = {}
    if a.name != "blind":
        start = time.perf_counter()
        config["R2"] = fit_selective(cases)
        config["R2"].update(stats(start))
    methods = {"R3a": "bisect", "R3b": "ddmin", "SP-static": "targeted"}
    for label, method in methods.items():
        if label.startswith("R") and a.name == "blind":
            continue
        start = time.perf_counter()
        p = AutocastProblem(
            a.model,
            a.example_inputs,
            a.decision_fn,
            controls=[c.example_inputs for c in cases[1:]],
        )
        plan = p.solve(method)
        config[label] = dict(
            mask=plan.promoted,
            trials=plan.trials,
            forwards=p.forwards,
            minimality=plan.minimality,
            **stats(start),
        )
    choice = plan.fit_gate()
    config["SP-gated"] = dict(
        gate=choice.config,
        control_rate=choice.control_rate,
        reason=choice.reason,
        forwards=p.forwards,
        replays=p.replays,
        selector="static" if choice.select(plan) is plan.program else "gated",
        **stats(start),
    )
    # Independent non-uniqueness audit, excluded from all discovery budgets.
    remaining = sorted(set(p.graph.names) - set(plan.promoted))
    audit = []
    for k in range(1, len(remaining) + 1):
        for disjoint in combinations(remaining, k):
            program = p.graph.compile(disjoint)
            with p.amp():
                errors = [
                    int(changed(p.decide(program(*c.args)), c.reference).sum())
                    for c in p.cases
                ]
            audit.append({"mask": disjoint, "errors": errors})
    config["disjoint"] = audit
    config["sites"] = p.graph.names
    config["endpoint"] = p.graph.endpoint
    config["repro"] = settle(plan, root / a.name)
    return config


def source_manifest():
    here = Path(__file__).resolve().parents[1]
    sources = [
        *here.glob("workloads/*.py"),
        *here.glob("workloads/*.json"),
        *here.glob("src/switchpoint/*.py"),
        Path(__file__).resolve(),
        here / "benchmarks/cuda_harness.py",
    ]
    return {str(p.relative_to(here)): digest(p) for p in sources}


def environment():
    return {
        "torch": str(torch.__version__),
        "python": platform.python_version(),
        "cudnn": torch.backends.cudnn.version(),
        "cuda": torch.version.cuda,
        "tf32": torch.backends.cuda.matmul.allow_tf32,
        "threads": torch.get_num_threads(),
        "deterministic": torch.are_deterministic_algorithms_enabled(),
    }


def freeze(root, archive):
    root.mkdir(parents=True, exist_ok=True)
    (root / "archive").mkdir()
    for name in ("repair.py", "search.py", "repro.py", "REPORT.md", "test_search.py"):
        if name in {"test_search.py", "REPORT.md"} and not (archive / name).exists():
            continue
        path = root / "archive" / name
        shutil.copyfile(archive / name, path)
        path.chmod(0o444)
    (root / "public_pack").mkdir()
    config = {
        "environment": environment(),
        "sources": source_manifest(),
        "policies": {},
    }
    for name in (*w.NAMES, "blind"):
        cases = (
            [blind(root)]
            if name == "blind"
            else [w.load(name, s) for s in ("discovery", "controls")]
        )
        for i, c in enumerate(cases):
            path = root / "public_pack" / f"{name}-{i}.pt"
            torch.save(
                {
                    "state": c.model.state_dict(),
                    "inputs": c.example_inputs,
                    "context": c.context,
                    "ids": c.ids,
                },
                path,
            )
            path.chmod(0o444)
    write(
        root / "public_manifest.json",
        {p.name: digest(p) for p in (root / "public_pack").glob("*.pt")},
    )
    for name in (*w.NAMES, "blind"):
        cases = (
            [blind(root)]
            if name == "blind"
            else [w.load(name, s) for s in ("discovery", "controls")]
        )
        for i, c in enumerate(cases):
            saved = torch.load(
                root / "public_pack" / f"{name}-{i}.pt", weights_only=True
            )
            assert row_hashes(c.example_inputs) == row_hashes(saved["inputs"])
            assert torch.equal(c.ids, saved["ids"])
            assert all(
                torch.equal(v, saved["state"][k])
                for k, v in c.model.state_dict().items()
            )
        config["policies"][name] = discover(cases, root)
        print("frozen", name, flush=True)
    config["archived_repro"] = test_repro(
        root / "archive/repro.py", root / "archive/run.log"
    )
    write(root / "config.json", config)
    files = [
        root / "config.json",
        root / "public_manifest.json",
        *root.glob("public_pack/*"),
        *root.glob("archive/*"),
        *root.glob("*/repro.py"),
        *root.glob("*/run.log"),
    ]
    write(
        root / "manifest.json",
        {str(p.relative_to(root)): digest(p) for p in files if p.is_file()},
    )


def run_r4(c, root):
    # Observe only actual calls to the original model during FP32 subset replay.
    rows = []

    def capture(module, args):
        if not torch.is_autocast_enabled("cpu"):
            rows.extend(row_hashes(args))

    hook = c.model.register_forward_pre_hook(capture)
    try:
        wrapper = import_file(root / "archive/repair.py").apply_repair(c.model)
        with amp():
            out = wrapper(*c.example_inputs)
    finally:
        hook.remove()
    lookup = {key: i for i, key in enumerate(row_hashes(c.example_inputs))}
    mask = torch.zeros(len(c.ids), dtype=torch.bool)
    mask[[lookup[key] for key in rows]] = True
    assert int(mask.sum()) == len(rows)
    return c.decision_fn(out), mask


def score(c, policy, root):
    g = AutocastGraph(c.model)
    assert list(g.names) == policy["sites"]
    n = len(c.ids)
    result = {
        "ids": c.ids.tolist(),
        "context": [x.tolist() for x in c.context],
        "hashes": row_hashes(c.example_inputs),
        "unit": c.unit,
        "methods": {},
    }

    def record(label, decisions, mask=(), events=None):
        result["methods"][label] = {
            "decisions": decisions.tolist(),
            "costs": c.costs(decisions, c.context).tolist(),
            "mask": mask,
            "events": events.tolist() if events is not None else None,
        }

    with amp():
        record("B0", c.decision_fn(c.model(*c.example_inputs)))

    def baseline():
        return c.model(*c.example_inputs)

    record("B1", c.decision_fn(baseline()), g.names)
    info = footprint(c.model, baseline, [])
    assert not info["uncounted_stages"]
    result["flops"] = {
        (g.endpoint if k == "head" else k): v for k, v in info["stage_flops"].items()
    }
    assert set(result["flops"]) == set(g.names)
    assert sum(result["flops"].values()) == info["counted_flops"]
    if c.name != "blind":
        dec, events, _ = selective(c, policy["R2"]["tau"])
        record("R2", dec, [g.endpoint], events)
        with amp():
            record(
                "R1",
                c.decision_fn(g.compile([g.endpoint])(*c.example_inputs)),
                [g.endpoint],
            )
    else:
        dec, mask = run_r4(c, root)
        record("R4", dec, g.names, mask[:, None])
    for key in ("R3a", "R3b", "SP-static"):
        if key in policy:
            mask = policy[key]["mask"]
            with amp():
                record(key, c.decision_fn(g.compile(mask)(*c.example_inputs)), mask)
    gate = policy["SP-gated"]["gate"]
    if gate:
        with amp():
            output, mask = g.gate(c.decision_fn, gate).run(*c.example_inputs)
        record("SP-gated", c.decision_fn(output), g.names, mask[:, None])
    else:
        result["methods"]["SP-gated"] = result["methods"]["SP-static"]
    assert len(set(result["hashes"])) == n
    return result


def summarize(row, subset=None):
    methods = row["methods"]
    reference = torch.tensor(methods["B1"]["decisions"])
    fast = torch.tensor(methods["B0"]["decisions"])
    base = torch.tensor(methods["B0"]["costs"], dtype=torch.float64)
    flips = changed(reference, fast)
    ix = torch.ones_like(flips) if subset is None else (flips if subset else ~flips)
    summary = {}
    for key, data in methods.items():
        pred = torch.tensor(data["decisions"])
        costs = torch.tensor(data["costs"], dtype=torch.float64)
        info = fidelity(reference[ix], pred[ix], costs[ix], base[ix])
        for k in ("changed", "costs", "decisions"):
            del info[k]
        rate, triggered = 1.0, 0
        if data["events"] is not None:
            events = torch.tensor(data["events"])[ix]
            rate = float(events.double().mean())
            triggered = int(events.any(1).sum())
        flops = sum(row["flops"][s] for s in data["mask"])
        info.update(
            triggers=triggered,
            promoted_pct=100 * rate * flops / sum(row["flops"].values()),
            total_cost=float(costs[ix].sum()),
            failed_ids=torch.tensor(row["ids"])[ix & changed(reference, pred)].tolist(),
        )
        summary[key] = info
    return summary


def evaluate(root):
    for name, sha in json.loads((root / "manifest.json").read_text()).items():
        assert digest(root / name) == sha
    cfg = json.loads((root / "config.json").read_text())
    assert cfg["sources"] == source_manifest() and cfg["environment"] == environment()
    raw = root / "raw"
    raw.mkdir()
    heldout = root / "heldout"
    heldout.mkdir()

    def seal(c, label):
        path = heldout / (label + ".pt")
        torch.save(
            {
                "inputs": c.example_inputs,
                "ids": c.ids,
                "context": c.context,
                "state": c.model.state_dict(),
            },
            path,
        )
        path.chmod(0o444)

    summary = {}
    for name in w.NAMES:
        policy = cfg["policies"][name]
        visible = set()
        for i, split in enumerate(("discovery", "controls", "heldout_unseen")):
            c = w.load(name, split)
            if i == 2:
                seal(c, name)
            row = score(c, policy, root)
            assert visible.isdisjoint(row["hashes"])
            visible.update(row["hashes"])
            write(raw / f"{name}-{split}.json", row)
            if i < 2:
                summary[f"{name}/S{i + 1}"] = summarize(row)
            else:
                summary[f"{name}/S3"] = summarize(row, True)
                summary[f"{name}/S4"] = summarize(row, False)
                summary[f"{name}/all"] = summarize(row)
        print("scored", name, flush=True)
    visible = set()
    for index in (None, 9831, 101, 102, 103, 104):
        c = blind(root, index or 9831, fresh=index is not None)
        if index is not None:
            seal(c, f"blind-{index}")
        row = score(c, cfg["policies"]["blind"], root)
        assert visible.isdisjoint(row["hashes"])
        visible.update(row["hashes"])
        label = str(index or "original")
        write(raw / f"blind-{label}.json", row)
        summary[f"blind/{label}"] = summarize(row)
        for flip in (True, False):
            summary[f"blind/{label}/{'flips' if flip else 'controls'}"] = summarize(
                row, flip
            )
        print("scored blind", label, flush=True)
    write(root / "comparison_results.json", summary)
    write(
        root / "heldout_manifest.json",
        {
            str(p.relative_to(root)): digest(p)
            for p in [
                *raw.glob("*.json"),
                *heldout.glob("*.pt"),
                root / "comparison_results.json",
            ]
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["freeze", "evaluate"])
    parser.add_argument("root", type=Path)
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.no_grad():
        if args.phase == "freeze":
            freeze(args.root, args.archive)
        else:
            evaluate(args.root)

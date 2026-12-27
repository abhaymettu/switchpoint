"""One CUDA process per suite. No provisioning or implicit model downloads.

Run python -m benchmarks.cuda_batch {development,scale,pretrained} OUTPUT.
Development expects cuda_dev's dev.pt plus archive/search.py and repair.py.
Scale uses the frozen PROFILE and checks scale.pt when supplied.
Pretrained runs inside the extracted replay pack with cache/ and frozen/src/.
Use --smoke for synthetic CPU adapter checks only. No CPU timings are reported.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
import traceback
from contextlib import contextmanager
from copy import deepcopy
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

import torch

from . import cuda_harness as h
from ._checksum import file_sha256


@contextmanager
def precision(method):
    enabled = method == "B1-tf32"
    prior = torch.backends.cudnn.allow_tf32
    with h.tf32(enabled):
        try:
            torch.backends.cudnn.allow_tf32 = enabled
            assert torch.backends.cudnn.allow_tf32 == enabled
            yield
        finally:
            torch.backends.cudnn.allow_tf32 = prior


class Clock:
    @staticmethod
    def measure(fn):
        # Separate streams of observations. Do not put a host barrier inside
        # the original event benchmark or infer request latency from it.
        result = h.measure(fn, warmup=20, iterations=100)
        samples = []
        for i in range(100):
            start = time.perf_counter_ns()
            fn(i)
            torch.cuda.synchronize()
            samples.append((time.perf_counter_ns() - start) / 1e6)
        result["wall"] = h.summarize(samples)
        result["allow_tf32"] = torch.backends.cuda.matmul.allow_tf32
        result["cudnn_allow_tf32"] = torch.backends.cudnn.allow_tf32
        return result


def ratios(times):
    if not times:
        return
    h.compare(times)
    for key in times:
        for clock in (None, "wall"):
            rows = {k: t[clock] if clock else t for k, t in times.items()}
            row = rows[key]
            for ref in ("B1", "B1-tf32"):
                if ref in rows:
                    row["speedup_vs_" + ref] = rows[ref]["p50_ms"] / row["p50_ms"]
            if "B0" in rows:
                row["overhead_vs_B0_pct"] = 100 * (
                    row["p50_ms"] / rows["B0"]["p50_ms"] - 1
                )


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, allow_nan=False))
    tmp.replace(path)


def attempt(fn):
    try:
        return fn()
    except Exception:  # noqa: BLE001 - preserve each failure in the audit
        return {"error": traceback.format_exc()}


def matrix(calls, cost, device, profile=False):
    from workloads.baselines import changed

    from . import cuda_dev

    times, results, errors = {}, {}, {}
    answers = {}
    for method, call in calls.items():
        try:
            with precision(method):
                pred, events = call()
                pred = pred.cpu()
                answers[method] = pred
                results[method] = {
                    "decisions": pred.tolist(),
                    "costs": cost(pred).tolist(),
                    "triggers": events.cpu().tolist() if events is not None else None,
                }
                del events
                if device == "cuda":
                    times[method] = Clock.measure(lambda i, call=call: call()[0])
                if not torch.equal(call()[0].cpu(), pred):
                    raise RuntimeError("Non-repeatable decision")
        except Exception:  # noqa: BLE001 - preserve each failure in the audit
            errors[method] = traceback.format_exc()
            print(method, errors[method][-450:], flush=True)
    if "B0" in answers and "B1" in answers:
        base = changed(answers["B1"], answers["B0"])
        for method, pred in answers.items():
            wrong = changed(answers["B1"], pred)
            results[method].update(
                flips=int(wrong.sum()),
                fixed=int((base & ~wrong).sum()),
                regressions=int((~base & wrong).sum()),
            )
    ratios(times)
    if profile and device == "cuda":

        def profile_work(call):
            # Keep the optional cold-scale adapter inside the same error
            # boundary as its work counter. Kernel profiling is independent.
            from . import cold_scale

            return cold_scale.profile(lambda: call()[0])

        for key in ("B0", "SP-static", "read", "SP-gated", "auto"):
            if key not in answers:
                continue
            results[key]["work"] = attempt(lambda key=key: profile_work(calls[key]))
        for key in ("B0", "B1", "B1-tf32", "SP-static", "read"):
            if key in answers:
                with precision(key):
                    results[key]["kernels"] = attempt(
                        lambda key=key: cuda_dev.kernels(calls[key])
                    )
    return {"results": results, "timings": times, "errors": errors}


def development(name, data, device):
    from switchpoint import AutocastProblem
    from workloads.baselines import FullPrecision

    from . import compare, cuda_dev

    if name == "blind":
        a = compare.blind(Path("."))
        b = compare.blind(Path("."), fresh=True).subset(slice(0, 4096))
        cases = {"fit1024": a, "fresh4096": b}
    else:
        cases = {s: cuda_dev.restore(name, data[name, s]) for s in cuda_dev.SPLITS}
        a, b = cases.values()
        if name in ("sequence", "retrieval"):
            for n in (1024, 4096):
                cases[f"repeat{n}"] = a.subset(torch.arange(n) % len(a.ids))

    def fit():
        p = AutocastProblem(
            a.model,
            a.example_inputs,
            a.decision_fn,
            examples=[] if name == "blind" else [b.example_inputs],
        )
        plan = p.solve()
        gate = plan.fit_gate(sync_mode="dynamic")
        return {
            "mask": plan.promoted,
            "config": gate.config,
            "reason": gate.reason,
            "trials": plan.trials,
            "forwards": p.forwards,
        }

    cpu = attempt(fit)
    for c in cases.values():
        c.ids = c.ids.to(device)
        c.example_inputs = tuple(x.to(device) for x in c.example_inputs)
    a.model.to(device)
    for c in cases.values():
        c.model = a.model
    started = time.monotonic()
    native = attempt(fit)

    # The older compare module hard-codes CPU autocast for selective replay.
    def amp(enabled=True):
        return torch.autocast(device, dtype=torch.bfloat16, enabled=enabled)

    with patch.object(compare, "amp", amp):
        r2 = (
            attempt(lambda: compare.fit_selective([a, b]))
            if name != "blind"
            else {"tau": 0.10}
        )
        fit_s = time.monotonic() - started
        source = native if native.get("config") else cpu
        report = {
            "cpu_fit": cpu,
            "native_fit": native,
            "gate_source": "native" if source is native else "cpu",
            "R2": r2,
            "discovery_s": fit_s,
            "rows": {},
        }
        # Build the graph on CPU. Only one model's weights are resident for
        # all methods. Reuse its original modules for the eager comparators.
        from switchpoint import AutocastGraph

        graph = AutocastGraph(a.model.cpu())
        model = graph.original.to(device)
        graph.trace.to(device)
        for c in cases.values():
            c.model = model
        head = FullPrecision(model.head)
        static = graph.compile(native.get("mask", cpu.get("mask", ())))
        gates = {}
        if source.get("config"):
            for mode in ("dynamic", "static"):
                gates[mode] = graph.gate(
                    a.decision_fn, dict(source["config"], sync_mode=mode)
                )
        if name == "blind":
            rival = compare.import_file(Path("archive/repair.py")).apply_repair(model)
        for split, c in cases.items():
            args = c.example_inputs

            def run(program, enabled=True, c=c, args=args):
                with amp(enabled):
                    return c.decision_fn(program(*args)), None

            def gated(mode, c=c, args=args):
                with amp():
                    y, mask = gates[mode].run(*args)
                    return c.decision_fn(y), mask

            calls = {
                "B1": lambda: run(model, False),
                "B1-tf32": lambda: run(model, False),
                "B0": lambda: run(model),
            }
            if "tau" in r2:
                calls["R2"] = lambda c=c: compare.selective(c, r2["tau"])[:2]
            if name == "blind":
                calls["R4"] = lambda: run(rival)
            if "mask" in native or "mask" in cpu:
                calls["SP-static"] = lambda: run(static)
            if gates:
                calls["SP-gated"] = lambda: gated("dynamic")
                calls["SP-capacity"] = lambda: gated("static")
            costs = lambda y, c=c: c.costs(y, c.context)
            row = matrix(calls, costs, device)
            if split in ("discovery", "fit1024"):
                row["bf16_stages"] = attempt(
                    lambda calls=calls: cuda_dev.trace(model, lambda: calls["B0"]()[0])[
                        1
                    ]
                )
            if name == "blind" and "R4" in row["results"]:
                batch_sizes = []
                hook = model.encoder.register_forward_pre_hook(
                    lambda m, inputs, sizes=batch_sizes: sizes.append(len(inputs[0]))
                )
                try:
                    observed = calls["R4"]()[0]
                    assert observed.tolist() == row["results"]["R4"]["decisions"]
                    row["results"]["R4"]["replayed"] = sum(batch_sizes[1:])
                finally:
                    hook.remove()
            original = model.head
            try:
                model.head = head
                r1 = matrix({"R1": lambda: run(model)}, costs, device)
            finally:
                model.head = original
            for key in ("results", "timings", "errors"):
                row[key].update(r1[key])
            if all(k in row["results"] for k in ("B0", "B1", "R1")):
                ref, base, pred = [
                    row["results"][k]["decisions"] for k in ("B1", "B0", "R1")
                ]
                row["results"]["R1"].update(
                    flips=sum(x != y for x, y in zip(ref, pred, strict=True)),
                    fixed=sum(
                        x != y and z == x
                        for x, y, z in zip(ref, base, pred, strict=True)
                    ),
                    regressions=sum(
                        x == y and z != x
                        for x, y, z in zip(ref, base, pred, strict=True)
                    ),
                )
            ratios(row["timings"])
            row["ids"] = c.ids.tolist()
            row["context"] = [x.tolist() for x in c.context]
            row["unit"] = c.unit
            report["rows"][split] = row
            print(
                name,
                split,
                {k: v.get("flips") for k, v in row["results"].items()},
                flush=True,
            )
    return report


def scale_case(name, spec, device):
    from . import cuda_scale as s

    source = s.build(name, 128, 512) if device == "cpu" else s.build(name)
    dev = dict(s.DEV[name])
    if device == "cpu":
        spec = dict(spec, n=32)
        dev.update(n=64)
    model = deepcopy(source).to(device)
    args = s._on_device(source, dev, device)[0]
    config = s.calibrate(name, *(s.predict(model, args, k) for k in ("B1", "B0", "R1")))

    def automatic(batch):
        from . import cold_scale

        plan, meta = cold_scale.fit(model, batch)
        return plan.program, meta, plan.problem.graph.original

    auto = attempt(lambda batch=args: automatic(batch))
    inputs, target, latent = s._on_device(source, spec, device)
    del args, source

    def run(method):
        pred = s.predict(model, inputs, method, config["thresholds"].get(method))
        return pred.decision, pred.triggered

    calls = {key: lambda key=key: run(key) for key in s.methods(name)}
    calls["B1-tf32"] = lambda: run("B1")
    report = {
        "config": config,
        "profile": spec,
        "dev": dev,
        "target": target.tolist(),
        "latent": latent.tolist(),
    }
    target = target.cpu()
    del latent
    if isinstance(auto, tuple):
        from . import cold_scale

        program, report["auto"], model = auto
        calls["auto"] = lambda: (cold_scale.predict(program, inputs), None)
    else:
        report["auto"] = auto
    gc.collect()
    report.update(matrix(calls, lambda y: y.ne(target).int(), device, profile=True))
    if device == "cuda":
        reverse = {}
        for key in reversed(calls):
            if key in report["timings"]:
                with precision(key):
                    reverse[key] = Clock.measure(lambda i, key=key: calls[key]()[0])
        ratios(reverse)
        report["reverse"] = reverse
    return report


def pretrained(name, out):
    from . import run_pretrained_unselected as replay

    cache = Path("cache")
    for filename, _, digest in replay_files(name):
        if file_sha256(cache / name / filename) != digest:
            raise ValueError(f"Checksum mismatch for {name}/{filename}")
    work = replay.load(name, cache, "cuda")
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
    info, plans = replay.discover(work, replay.snapshot(Path("frozen/src")), "cuda")
    del plans
    gc.collect()
    counts = attempt(lambda: replay.flops(work))
    policies = {}
    for method in (*replay.POLICIES, "B1-tf32"):
        stats = policies[method] = {}
        try:
            with (
                precision(method),
                replay.Ordinary(work, "B1" if method == "B1-tf32" else method) as fn,
            ):
                replay.execute(work, method, fn, "cuda", Clock, rows, stats)
        except Exception:  # noqa: BLE001 - preserve each failure in the audit
            stats["failure"] = traceback.format_exc()
        print(name, method, stats.get("failure", "ok")[-350:], flush=True)
        save(out / (name + ".json"), {"rows": rows, "policies": policies})
    ratios({k: v["cuda"] for k, v in policies.items() if "cuda" in v})
    return {
        "rows": rows,
        "discovery": info,
        "policies": policies,
        "counts": counts,
        "summary": attempt(lambda: replay.summarize(rows, policies, counts, 16)),
    }


def replay_files(name):
    from workloads.pretrained_unselected import files

    return files(name)


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("suite", choices=("development", "scale", "pretrained"))
    p.add_argument("out", type=Path)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    device = "cpu" if a.smoke else "cuda"
    env = {"smoke": True} if a.smoke else h.configure()
    print(env, flush=True)
    if a.suite == "development":
        from . import cuda_dev

        data = torch.load("dev.pt", map_location="cpu", weights_only=True)
        assert set(data) == {(n, s) for n in cuda_dev.NAMES for s in cuda_dev.SPLITS}
        names = (*cuda_dev.NAMES, "blind")
        run = lambda n: development(n, data, device)
    elif a.suite == "scale":
        from . import cuda_scale

        data = cuda_scale.PROFILE
        if Path("scale.pt").exists():
            assert torch.load("scale.pt", map_location="cpu", weights_only=True) == data
        names = data
        run = lambda n: scale_case(n, data[n], device)
    else:
        assert not a.smoke
        env["packages"].update(
            {
                k: version(k)
                for k in (
                    "torchvision",
                    "transformers",
                    "tokenizers",
                    "safetensors",
                    "pillow",
                    "pyarrow",
                    "numpy",
                )
            }
        )
        names = ("vision", "sentiment", "autocomplete")
        run = lambda n: pretrained(n, a.out)
    save(a.out / (a.suite + ".env.json"), env)
    for name in names:
        start = time.monotonic()
        result = attempt(lambda name=name: run(name))
        result.update(env=env, seconds=time.monotonic() - start)
        save(a.out / (name + ".json"), result)
        print(name, result["seconds"], result.get("error", "ok")[-700:], flush=True)
        gc.collect()


if __name__ == "__main__":
    main()

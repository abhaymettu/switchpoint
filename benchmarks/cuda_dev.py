"""Development-only adapter for the four public decision workloads. See benchmarks/README.md."""

from __future__ import annotations

import argparse
import gc
import hashlib
import itertools
import json
import time
import traceback
from pathlib import Path

import torch
from torch import nn

from . import cuda_harness as h

NAMES = ("radio", "retrieval", "sequence", "braking")
SPLITS = ("discovery", "controls")
DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16}


def export_dev(path):
    """Only the chosen examples and original FP32 state cross the device boundary."""
    import workloads

    data = {}
    for name in NAMES:
        for split in SPLITS:
            case = workloads.load(name, split)
            data[name, split] = {
                "state": case.model.state_dict(),
                "inputs": case.example_inputs,
                "context": case.context,
                "ids": case.ids,
                "unit": case.unit,
            }
            rebuilt = restore(name, data[name, split])
            for mode in (None, *DTYPES.values()):
                assert torch.equal(
                    predict(case, case.model, mode),
                    predict(rebuilt, rebuilt.model, mode),
                )
            if split == "controls" and set(
                data[name, "discovery"]["ids"].tolist()
            ) & set(case.ids.tolist()):
                raise ValueError("overlapping development samples")
    torch.save(data, path)


def restore(name, record):
    """Reconstruct only the model architecture. Never generate a new population on CUDA."""
    import workloads as w
    from workloads import braking, radio, retrieval, sequence

    weights = record["state"]
    if name == "retrieval":
        model = retrieval.Search(
            *(
                weights[k]
                for k in ("encoder.weight", "router.weight", "index", "vectors")
            )
        )
        decision, cost = retrieval.nearest, w._miss
    elif name == "sequence":
        model = sequence.Reverser()
        decision, cost = w._symbols, w._errors
    elif name == "radio":
        model = nn.Sequential()
        model.add_module(
            "head", nn.Linear(*reversed(weights["head.weight"].shape), bias=False)
        )
        decision, cost = radio.decode, w._errors
    elif name == "braking":
        model = braking.BrakePlanner()
        decision, cost = braking.braking_action, braking.overrun
    else:
        raise ValueError(name)
    model.load_state_dict(weights, strict=True)
    model.eval().requires_grad_(False)
    return w.Case(
        name,
        model,
        record["inputs"],
        record["context"],
        record["ids"],
        decision,
        cost,
        record["unit"],
    )


def variants(model):
    """Exhaust only the small public stage sets, without using any decisions for selection."""
    internal = tuple(k for k, _ in model.named_children() if k != "head")
    yield "B1", ()
    yield "TF32", ()
    yield "B0", ()
    yield "R1", ("head",)
    if internal:
        yield "body_scoped", internal
    for length in range(1, len(internal) + 1):
        for subset in itertools.combinations(internal, length):
            yield "+".join(subset), subset
            yield "+".join((*subset, "head")), (*subset, "head")


class MixedHead(nn.Module):
    """Place a single autocast scope at the head rather than wrapping each body call."""

    def __init__(self, head, dtype):
        super().__init__()
        self.head = head
        self.dtype = dtype

    def forward(self, *args):
        with torch.amp.autocast(args[0].device.type, dtype=self.dtype):
            return self.head(*args)


def prepare(case, device, dtype, label, stages):
    from workloads.baselines import promote

    if label == "body_scoped":
        model = promote(case.model)
        model.head = MixedHead(model.head, dtype)
        return model.to(device), None
    return promote(case.model, *stages).to(device), None if label in (
        "B1",
        "TF32",
    ) else dtype


def predict(case, model, dtype):
    device = case.example_inputs[0].device.type
    with torch.amp.autocast(device, dtype=dtype, enabled=dtype is not None):
        return case.decision_fn(model(*case.example_inputs))


def trace(model, run):
    outputs = {}
    hooks = []

    def observe(name):
        def hook(module, args, result):
            out = result if isinstance(result, tuple) else (result,)
            info = outputs.setdefault(name, {"calls": 0, "dtypes": [], "shapes": []})
            info["calls"] += 1
            for key, v in [
                ("dtypes", [str(t.dtype) for t in out]),
                ("shapes", [list(t.shape) for t in out]),
            ]:
                if v not in info[key]:
                    info[key].append(v)

        return hook

    try:
        for name, stage in model.named_children():
            hooks.append(stage.register_forward_hook(observe(name)))
        return run().cpu(), outputs
    finally:
        for hook in hooks:
            hook.remove()


def kernels(run):
    """Kernel labels are supporting evidence only. No instruction counts inferred."""
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:
        run()
        torch.cuda.synchronize()
    return sorted({e.name for e in p.events() if str(e.device_type).endswith("CUDA")})


def optional(fn):
    try:
        return fn()
    except (
        ImportError,
        RuntimeError,
        ValueError,
        TypeError,
        AttributeError,
        AssertionError,
    ) as exc:
        return {"unavailable": f"{type(exc).__name__}: {exc}"}


def evaluate(case, device, dtype, label, stages, timed, profile=False):
    model, amp = prepare(case, device, dtype, label, stages)
    forced = (
        list(dict(model.named_children())) if label in ("B1", "TF32") else list(stages)
    )
    info = {
        "autocast": str(amp) if amp else None,
        "head_only_autocast": str(dtype) if label == "body_scoped" else None,
        "allow_tf32": label == "TF32",
        "promoted": forced,
        "module_count": len(list(model.children())),
    }

    def run():
        return predict(case, model, amp)

    with h.tf32(info["allow_tf32"]):
        if timed:
            timing = h.measure(lambda _: run())
        else:
            timing = None
        answer, info["stage_outputs"] = trace(model, run)
        if not torch.equal(answer, run().cpu()):
            raise RuntimeError("non-repeatable decision")
        info["footprint"] = optional(lambda: h.footprint(model, run, forced))
        if profile:
            info["kernel_names"] = optional(lambda: kernels(run))
    return answer, info, timing


def diagnostics(case, device, dtype):
    """One exhaustive forward per predetermined variant, separate from profiling/timing."""
    results = {}
    passes = 0
    for label, stages in variants(case.model):
        if label == "TF32":
            continue
        try:
            passes += 1
            model, amp = prepare(case, device, dtype, label, stages)
            results[label] = predict(case, model, amp).cpu().tolist()
            del model
        except (RuntimeError, ValueError) as exc:
            results[label] = str(exc)
    return results, passes, 0


def inspect_case(case, split, device, dtype):
    cuda = device == "cuda"
    case.example_inputs = tuple(t.to(device) for t in case.example_inputs)
    result = {
        "name": case.name,
        "split": split,
        "dtype": str(dtype),
        "ids": case.ids.tolist(),
        "unit": case.unit,
        "batch": len(case.ids),
        "shapes": [list(t.shape) for t in case.example_inputs],
        "state_shapes": {k: list(v.shape) for k, v in case.model.state_dict().items()},
        "methods": {},
        "timings": {},
        "errors": {},
    }
    if cuda and split == "discovery":
        out, result["discovery_cost"] = h.discovery(
            lambda: diagnostics(case, device, dtype)
        )
        result["search_decisions"] = out
    answers = {}
    for label, stages in variants(case.model):
        if not cuda and label == "TF32":
            continue
        if cuda:
            gc.collect()
        try:
            answer, info, timing = evaluate(
                case,
                device,
                dtype,
                label,
                stages,
                timed=cuda and label != "TF32",
                profile=cuda and split == "discovery" and label == "B0",
            )
            answers[label] = answer
            result["methods"][label] = info
            if timing:
                result["timings"][label] = timing
        except (RuntimeError, ValueError):
            if label == "B1":
                raise
            result["errors"][label] = traceback.format_exc()
    h.compare(result["timings"])
    costs = {k: case.costs(a, case.context) for k, a in answers.items()}
    for label, answer in answers.items():
        info = result["methods"][label]
        info.update(h.fidelity(answers["B1"], answer, costs[label], costs.get("B0")))
        if "search_decisions" in result and label != "TF32":
            info["agrees_with_search"] = (
                answer.tolist() == result["search_decisions"][label]
            )
    return result


def candidates(rows):
    """Keep the best internal-only patch and the smallest sufficient composite, if different."""
    disc, ctrl = (r["methods"] for r in rows)
    body = [
        k
        for k in disc
        if k in ctrl and k not in ("B1", "TF32", "B0", "R1", "body_scoped")
    ]

    def rank(k):
        return (-disc[k]["matches"], -ctrl[k]["matches"], len(disc[k]["promoted"]), k)

    best = sorted(body, key=rank)
    internal = [k for k in best if "head" not in disc[k]["promoted"]]
    return list(dict.fromkeys(internal[:1] + best[:1]))


def batch_trial(case, batch, dtype, labels, repeat):
    indices = torch.arange(batch) % len(case.ids)
    case.example_inputs = tuple(t[indices].cuda() for t in case.example_inputs)
    row = {
        "name": case.name,
        "batch": batch,
        "dtype": str(dtype),
        "repeat": repeat,
        "shapes": [list(t.shape) for t in case.example_inputs],
        "timings": {},
        "matches": {},
    }
    variants_map = dict(variants(case.model))

    def trial(label):
        model, amp = prepare(case, "cuda", dtype, label, variants_map[label])

        def run(_):
            return predict(case, model, amp)

        decision = run(0).cpu()
        row["timings"][label] = h.measure(run)
        if batch == 1024 and repeat == 0 and label == "B0":
            row["kernel_names"] = optional(lambda: kernels(lambda: run(0)))
        return decision

    answers = {
        label: trial(label) for label in (labels if repeat % 2 == 0 else labels[::-1])
    }
    for k, answer in answers.items():
        row["matches"][k] = int(
            (answer == answers["B1"]).reshape(batch, -1).all(1).sum()
        )
    h.compare(row["timings"])
    return row


def crossing_pairs(rows, name, dtype, label):
    """Find brackets where both timing orders switch from slower to faster than FP32."""
    speeds = {}
    for row in rows:
        if (
            row["name"] == name
            and row["dtype"] == str(dtype)
            and label in row["timings"]
        ):
            speeds.setdefault(row["batch"], []).append(
                row["timings"][label]["speedup_vs_B1"]
            )
    previous = None
    for batch, ratios in sorted(speeds.items()):
        if len(ratios) < 2:
            continue
        if max(ratios) < 1:
            previous = batch
        if previous is not None and min(ratios) > 1:
            yield previous, batch
            previous = None


def run_suite(path, output, cuda, sweep):
    start = time.monotonic()
    device = "cuda" if cuda else "cpu"
    metadata = (
        h.configure()
        if cuda
        else {"torch": str(torch.__version__), "functional_only": True}
    )
    torch.set_num_threads(1)
    data = torch.load(path, map_location="cpu", weights_only=True)
    if set(data) != set(itertools.product(NAMES, SPLITS)):
        raise ValueError("expected exactly the development cases")
    report = {
        "device": device,
        "environment": metadata,
        "input_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "cases": [],
        "sweep": [],
        "errors": [],
        "complete": False,
    }

    def save():
        tmp = output.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, allow_nan=False) + "\n")
        tmp.replace(output)

    print(metadata, flush=True)
    work = []
    for name, (key, dtype) in itertools.product(NAMES, DTYPES.items()):
        rows = []
        for split in SPLITS:
            gc.collect()
            try:
                row = inspect_case(
                    restore(name, data[name, split]), split, device, dtype
                )
            except (RuntimeError, ValueError, TypeError, AttributeError):
                report["errors"].append([name, key, split, traceback.format_exc()])
                save()
                continue
            print(
                name,
                split,
                key,
                {k: m["matches"] for k, m in row["methods"].items()},
                "errors",
                list(row["errors"]),
                flush=True,
            )
            report["cases"].append(row)
            rows.append(row)
            save()
        if cuda and sweep and len(rows) == 2 and name != "radio":
            patches = candidates(rows)
            labels = ["B0", "B1", "R1"] + patches
            if "body_scoped" in rows[0]["timings"]:
                labels.append("body_scoped")
            if patches and all(k in rows[0]["timings"] for k in labels):
                work.append((name, dtype, labels))
    for batch in (8, 64, 256, 1024, 4096, 16384, 32768):
        for name, dtype, labels in work:
            for repeat in range(2):
                if time.monotonic() - start > 325:
                    report["sweep_truncated"] = True
                    save()
                    return
                try:
                    row = batch_trial(
                        restore(name, data[name, "discovery"]),
                        batch,
                        dtype,
                        labels,
                        repeat,
                    )
                    report["sweep"].append(row)
                except (RuntimeError, ValueError, TypeError, AttributeError):
                    report["errors"].append(
                        [name, str(dtype), batch, traceback.format_exc()]
                    )
                    break
        if work:
            print("finished batch", batch, flush=True)
            save()
    # Refine reproducible crossings on the eight-row discovery grid only.
    for name, dtype, labels in work:
        for patch in labels[3:]:
            for low, high in crossing_pairs(report["sweep"], name, dtype, patch):
                while high - low > 8 and time.monotonic() - start < 310:
                    batch = ((low + high) // 16) * 8
                    subset = ["B0", "B1", patch]
                    trials = [
                        batch_trial(
                            restore(name, data[name, "discovery"]),
                            batch,
                            dtype,
                            subset,
                            repeat,
                        )
                        for repeat in range(2)
                    ]
                    report["sweep"].extend(trials)
                    save()
                    ratios = [row["timings"][patch]["speedup_vs_B1"] for row in trials]
                    if min(ratios) > 1:
                        high = batch
                    elif max(ratios) < 1:
                        low = batch
                    else:
                        break
    report["complete"] = True
    save()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["export", "functional", "cuda"])
    parser.add_argument("pack", type=Path)
    parser.add_argument("--output", type=Path, default=Path("measurements.json"))
    parser.add_argument(
        "--sweep",
        action="store_true",
        help="replicate discovery rows to test batch scaling",
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    with torch.inference_mode():
        if args.mode == "export":
            export_dev(args.pack)
        else:
            run_suite(args.pack, args.output, args.mode == "cuda", args.sweep)


if __name__ == "__main__":
    main()

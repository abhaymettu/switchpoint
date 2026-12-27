"""Compare the same decisions, control set and timing protocol across methods."""

from __future__ import annotations

import argparse
import copy
import json
import math
import platform
import random
import statistics
import subprocess
import sys
from pathlib import Path

import torch
from cases import Endpoint, Routed, pick, source_band

from switchpoint import METHODS, Problem, benchmark, break_even, evaluate_gate
from switchpoint.benchmark import latency, peak_bytes


class Manual(Routed):
    """Independent hand patch of the two sites needed for this example."""

    def forward(self, x, features):
        h = self.stem(features.to(self.stem.weight.dtype))
        z = self.router(x)
        route = (z - 1.0).to(h.dtype) > 0
        scale = self.body(h).abs().mean(dim=-1, keepdim=True) + 16.0
        return self.head(torch.where(route, scale, -scale))


def interleaved(probes, repeats):
    """Each round executes every policy in shuffled order on the same input sequence."""
    names = list(probes)
    rng = random.Random(671)
    samples = {key: [] for key in names}
    for step in range(5 + repeats):
        rng.shuffle(names)
        for key in names:
            program, inputs = probes[key]
            elapsed = latency(program, inputs, warmup=0, repeats=1)["median_us"]
            if step >= 5:
                samples[key].append(elapsed)
    return {
        key: {
            "samples_us": vals,
            "median_us": statistics.median(vals),
            "p90_us": sorted(vals)[math.ceil(0.9 * repeats) - 1],
        }
        for key, vals in samples.items()
    }


def compare(problem, repeats):
    plans = {}
    methods = list(METHODS)
    # Re-run discovery in varied order. Common endpoint validation is explicitly separate.
    rng = random.Random(316)
    searches = {m: [] for m in methods}
    for _ in range(5):
        rng.shuffle(methods)
        for method in methods:
            p = problem.solve(method)
            searches[method].append(p.discovery.search_seconds)
            plans[method] = p
    rng.shuffle(methods)
    rows = {}
    args = [c.args for c in problem.cases]
    timing = interleaved({m: (plans[m].program, args) for m in methods}, repeats)
    for method in methods:
        row = benchmark(plans[method], repeats=1, warmup=0)
        row.update(timing[method])
        row["search_samples_s"] = searches[method]
        row["median_search_ms"] = 1000 * statistics.median(searches[method])
        rows[method] = row
    return {"evidence": problem.evidence(), "methods": rows}, plans[
        "switchpoint_targeted"
    ]


def routed(directory, device, width, batch, repeats):
    module = Routed(width).to(device).eval()
    features = torch.randn(batch, width, device=device)

    def pair(x):
        return torch.full((batch, 1), x, device=device), features

    fail = pair(1.001)
    control = pair(0.75)
    p = Problem(module, fail, pick, controls=[control])
    data, plan = compare(p, repeats)
    assert plan.promoted == ("router", "sub")
    forced_head = p.solve("selective_output_recompute", threshold=float("inf"))
    assert forced_head.triggered == (True, True) and not forced_head.sufficient
    data["always_recompute_head"] = forced_head.report()
    gate = plan.fit_gate()
    unseen = [pair(v) for v in [1.002, 1.003, 0.9998, 1.0, 1.5, 0.5, 1.25, 0.25]]
    data["width"], data["batch"] = width, batch
    data["gate"] = {
        "monitor": gate.monitor,
        "threshold": gate.threshold,
        "frontier": gate.frontier,
        "replayed_sites": gate.replayed_sites,
        "heldout_values": [float(x[0, 0]) for x, _ in unseen],
        "output": evaluate_gate(p, plan.gated(0.01), unseen, repeats=repeats),
        "fitted": evaluate_gate(p, gate, unseen, repeats=repeats),
        "source": evaluate_gate(
            p,
            plan.gated(0.0, monitor="x", margin_fn=source_band),
            unseen,
            repeats=repeats,
        ),
        "full": evaluate_gate(
            p, plan.fit_gate(fallback="reference"), unseen, repeats=repeats
        ),
    }
    assert data["gate"]["source"]["errors"] == 0
    assert data["gate"]["source"]["false_triggers"] == 0
    # Isolate monitor cost on a no-fire stream and actual replay work on a trigger stream.
    fast = p.solve("fast").program
    whole = p.solve("whole_fp32").program
    manual = Manual(width).to(device).eval()
    manual.load_state_dict(module.state_dict())
    manual.stem.bfloat16()
    manual.body.bfloat16()
    manual.head.bfloat16()
    eager_lo = copy.deepcopy(module).bfloat16()

    def low(x, features):
        return eager_lo(x.bfloat16(), features.bfloat16())

    with torch.inference_mode():
        for args in unseen:
            assert torch.equal(manual(*args), plan(*args))
            assert torch.equal(module(*args), whole(*args))
            assert torch.equal(low(*args), fast(*args))
        saved = [gate.fast(*args)[2][: len(gate.frontier)] for args in unseen[:4]]
    probes = {
        "no_fire_fast": (fast, unseen[4:]),
        "no_fire_gate": (gate, unseen[4:]),
        "fire_gate": (gate, unseen[:4]),
        "replay": (gate.replay, saved),
        "static": (plan.program, unseen),
        "whole": (whole, unseen),
        "direct_fp32": (module, unseen),
        "direct_bf16": (low, unseen),
        "manual_patch": (manual, unseen),
        "fx_interpreter": (torch.fx.Interpreter(plan.program).run, unseen),
    }
    probes["fitted"] = (gate, unseen)
    probes["source"] = (plan.gated(0.0, monitor="x", margin_fn=source_band), unseen)
    probes["output"] = (plan.gated(0.01), unseen)
    probes["full"] = (plan.fit_gate(fallback="reference"), unseen)
    data["timing"] = timing = interleaved(probes, repeats)

    def cost(name):
        return timing[name]["median_us"]

    monitor_us = cost("no_fire_gate") - cost("no_fire_fast")
    data["gate"]["monitor_us"] = monitor_us
    data["timing_pick"] = min(("static", "whole"), key=cost)
    data["gate"]["break_even"] = {
        rival: break_even(cost("no_fire_fast"), monitor_us, cost("replay"), cost(rival))
        for rival in ("static", "whole")
    }
    data["gate"]["peak_incremental_bytes"] = max(
        peak_bytes(gate, a) for a in (fail, control)
    )
    if width == 16:
        script = plan.emit_reproducer(directory / "reproduce.py")
        result = subprocess.run(
            [sys.executable, "-I", str(script)],
            text=True,
            check=True,
            capture_output=True,
        )
        (directory / "reproduce.log").write_text(result.stdout)
        (directory / "repaired_forward.py").write_text(plan.program.code)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--repeats", type=int, default=31)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(7839)
    dest, device = args.dest, args.device
    dest.mkdir(exist_ok=True, parents=True)
    environment = {
        "torch": str(torch.__version__),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "device": device,
        "threads": torch.get_num_threads(),
        "seed": 7839,
        "repeats": args.repeats,
        "warmup": 5,
        "timing_order": "per-round seeded shuffle",
        "dtype": "bfloat16",
        "reference": "float32",
        "gpu": torch.cuda.get_device_name(device)
        if device.startswith("cuda")
        else None,
    }
    (dest / "environment.json").write_text(json.dumps(environment, indent=2))
    endpoint = Problem(
        Endpoint().to(device),
        torch.tensor([[1.0, 0.0]], device=device),
        pick,
        controls=[torch.tensor([[1.0, 1.0]], device=device)],
    )
    data, _ = compare(endpoint, args.repeats)
    (dest / "endpoint.json").write_text(json.dumps(data, indent=2))
    for width, batch in [(16, 1), (256, 32)]:
        data = routed(dest, device, width, batch, args.repeats)
        (dest / f"routed_{width}.json").write_text(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()

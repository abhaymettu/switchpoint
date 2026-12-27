"""CPU engineering check on fresh synthetic examples.

    python -m benchmarks.eager_coverage OUTPUT_DIR [--held]

Each invocation produces the three standalone examples, raw decisions and
paired timing samples. Keep these files separate from the library.
"""

import argparse
import json
import platform
import statistics
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import torch

from switchpoint.coverage import Call, EagerProblem

from .coverage_models import controls, decide, inputs, model_for
from .coverage_probe import probe


def verify_output(a, b):
    assert type(a) is type(b)
    if not torch.is_tensor(a):
        a, b = vars(a), vars(b)
    torch.testing.assert_close(a, b, rtol=0, atol=0)


def evaluate(call, model, plan):
    p = plan.problem
    empty = p.graph.compile()
    with torch.amp.autocast("cpu", enabled=False):
        ref = call.run(model)
        verify_output(ref, call.run(empty))
        verify_output(ref, call.run(plan))
        ref = decide(ref)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        native = call.run(model)
        verify_output(native, call.run(empty))
        low = decide(native)
        repaired = decide(call.run(plan))
    return {
        "empty_fp32_exact": True,
        "empty_amp_exact": True,
        "plan_fp32_exact": True,
        "reference": ref.tolist(),
        "amp": low.tolist(),
        "plan": repaired.tolist(),
        "rows": len(ref),
        "flips": int((low != ref).sum()),
        "remaining": int(((ref != low) & (ref != repaired)).sum()),
        "regressions": int(((ref == low) & (ref != repaired)).sum()),
    }


def timings(call, model, plan):
    empty = plan.problem.graph.compile()
    assert empty is plan.problem.graph.original
    programs = {
        "direct": model,
        "empty": replace(plan, promoted=(), program=empty),
        "repair": plan.program,
    }
    micros = {name: [] for name in programs}
    repeats = 35
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        for fn in programs.values():
            for _ in range(5):
                call.run(fn)
        for i in range(21):
            names = list(programs)
            order = names[i % 3 :] + names[: i % 3]
            for name in order:
                fn = programs[name]
                start = time.perf_counter_ns()
                for _ in range(repeats):
                    call.run(fn)
                micros[name].append((time.perf_counter_ns() - start) / (1000 * repeats))
    ratios = {
        k: statistics.median(x / y for x, y in zip(v, micros["direct"]))
        for k, v in micros.items()
        if k != "direct"
    }
    return {"calls_per_sample": repeats, "paired_median_ratio": ratios, "us": micros}


@torch.no_grad()
def run(name, path, held):
    model = model_for(name)
    discovery = Call(*inputs(name, 100, 512))
    seed, control = controls(name, model)
    clean = Call(*control)
    p = EagerProblem(model, discovery, decide, controls=[clean])
    plan = p.solve()
    result = {
        "probe": probe(name),
        "control_seed": seed,
        "sites": p.graph.names,
        "selected": plan.promoted,
        "trials": plan.trials,
        "minimality": plan.minimality,
        "discovery": evaluate(discovery, model, plan),
        "controls": evaluate(clean, model, plan),
        "timing": timings(clean, model, plan),
    }
    for split in ("discovery", "controls"):
        assert result[split]["remaining"] == result[split]["regressions"] == 0
    assert result["discovery"]["flips"] and not result["controls"]["flips"]
    repro = plan.export_reproducer(path / (name + ".py"))
    check = subprocess.run(
        [sys.executable, "-I", str(repro.resolve())],
        cwd=path,
        text=True,
        capture_output=True,
        timeout=60,
        check=False,
    )
    assert check.returncode == 0 and "verified" in check.stdout, check.stderr
    result["replay"] = {"bytes": repro.stat().st_size, "log": check.stdout}
    if held:
        unseen = Call(*inputs(name, 300, 512, length=5, padding=False))
        result["held"] = evaluate(unseen, model, plan)
    (path / (name + ".json")).write_text(json.dumps(result, indent=2) + "\n")
    assert result["timing"]["paired_median_ratio"]["empty"] <= 1.5
    print(name, plan.promoted, result["timing"]["paired_median_ratio"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--held", action="store_true")
    options = parser.parse_args()
    options.output.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    print(
        platform.python_version(),
        torch.__version__,
        platform.machine(),
        torch.get_num_threads(),
    )
    for architecture in ("cnn", "encoder", "lm"):
        run(architecture, options.output, options.held)

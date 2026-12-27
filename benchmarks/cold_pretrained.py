"""Frozen native AMP arm of the locked pretrained comparison."""

from __future__ import annotations

import signal
import time
import traceback

import torch

SNAPSHOT_ID = "frozen-native"
SOURCE_HASH = "065af8913322ee1a195ddc47bfade13549cc88c3ad752a39767e6baad38879a9"


def discover(work, frozen, device):
    from .run_pretrained_unselected import deadline, decision, high_water, sync

    batches = [next(b for b in work.batches if b.split == s) for s in ("S1", "S2")]
    first, second = (b.inputs for b in batches)
    report = {
        "commit": getattr(frozen, "source_commit", None),
        "calibration_rows": sum(len(t[0]) for t in (first, second)),
        "offsets": [b.offset for b in batches],
        "backwards": 0,
    }
    sync(device)
    started = time.perf_counter()
    try:
        trace = torch.fx.symbolic_trace(work.module)
        report["fx_nodes"] = len(list(trace.graph.nodes))
        del trace
    except Exception:
        report["fx_failure"] = traceback.format_exc()
    report["fx_s"] = time.perf_counter() - started
    runners = {}
    if device == "cpu":
        old = signal.signal(signal.SIGALRM, deadline)
        signal.alarm(180)
    else:
        torch.cuda.reset_peak_memory_stats()
    problem = None
    started = time.perf_counter()
    try:
        problem = frozen.autocast_problem(
            work.module, first, decision, examples=[second], fast_dtype=torch.bfloat16
        )
        report.update(
            backend=type(problem).__name__,
            fallback=getattr(problem, "fallback_reason", None),
            fx_forwards=getattr(problem, "fx_forwards", 0),
            sites=problem.graph.names,
            calibration_flips=[int(c.changed.sum()) for c in problem.cases],
            calibration_forwards=problem.forwards,
        )

        def amp(program):
            def run(*args):
                with problem.amp():
                    return program(*args)

            return run

        runners["SP_fast"] = amp(problem.graph.compile())
        plan = problem.solve()
        report.update(
            promoted=plan.promoted, trials=plan.trials, minimality=plan.minimality
        )
        runners["SP"] = amp(plan.program)
    except Exception:
        report["solver_failure"] = traceback.format_exc()
    finally:
        if device == "cpu":
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old)
        else:
            sync(device)
            report["cuda_peak_mib"] = torch.cuda.max_memory_allocated() / 2**20
        report["solve_wall_s"] = time.perf_counter() - started
        report["forwards"] = None if problem is None else problem.forwards
        report["process_hwm_mib"] = high_water()
    return report, runners

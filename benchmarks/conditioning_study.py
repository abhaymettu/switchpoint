"""CPU BF16 retrieval. Count actual replays and disagreements on fixed shifts."""

from collections import Counter, defaultdict

import torch

from switchpoint import AutocastGraph, AutocastProblem
from switchpoint.conditioning import ConditionedGate, fit_conditioning
from .r4 import repair, search


def noise(n, seed):
    return torch.randn(n, 64, generator=torch.Generator().manual_seed(seed))


def batches(model, gallery, seed):
    yield "unseen", search.queries(gallery, torch.arange(1024, 5121), 9999)
    if seed != 9831:
        return
    vectors = torch.linalg.svd(model.encoder.weight, full_matrices=True).Vh
    z = noise(1024, 4242)
    row = (z @ vectors[:32].T) @ vectors[:32]
    for pct in (0, 50, 75, 90, 95, 98, 99):
        yield "cancellation", z - (pct / 100) * row
    z = noise(2048, 314)
    row = (z @ vectors[:32].T) @ vectors[:32]
    null = (z @ vectors[32:].T) @ vectors[32:]
    yield "cancellation", 0.002 * row + null
    yield "gaussian", noise(10240, 2026)


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    totals = defaultdict(Counter)
    for seed in (9831, 101, 102, 103, 104):
        model, gallery = search.build_index(seed)
        model.eval().requires_grad_(False)
        if seed == 9831:
            x = search.queries(gallery, torch.arange(1024), 384)
            problem = AutocastProblem(model, x, search.nearest)
            cfg = problem.solve().fit_gate().config
            spec = fit_conditioning(problem, cfg, mechanism="spectral").config
        graph = AutocastGraph(model)
        gates = {
            "SP-gated": graph.gate(search.nearest, cfg),
            "SP-cond": ConditionedGate(graph, search.nearest, spec),
        }
        rival = repair.apply_repair(model)
        for label, x in batches(model, gallery, seed):
            count = totals[label]
            ref = search.nearest(model(x))
            count["rows"] += len(x)
            with torch.autocast("cpu", dtype=torch.bfloat16):
                count["flips"] += int((search.nearest(model(x)) != ref).sum())
                for key, gate in gates.items():
                    out, mask = gate.run(x)
                    count[key + " replay"] += int(mask.sum())
                    count[key + " errors"] += int((search.nearest(out) != ref).sum())
                # The wrapper calls the full model only for its FP32 replay.
                sizes = []
                hook = model.register_forward_pre_hook(
                    lambda module, args: sizes.append(len(args[0]))
                )
                try:
                    result = search.nearest(rival(x))
                finally:
                    hook.remove()
                count["R4 replay"] += sum(sizes)
                count["R4 errors"] += int((result != ref).sum())
    for label, count in totals.items():
        print(label, dict(count))


if __name__ == "__main__":
    main()

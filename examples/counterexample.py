"""Run with `python examples/counterexample.py` after installing Switchpoint."""

import json

import torch
from cases import identity, parity, pick, saturated

from switchpoint import Problem, evaluate_gate, margin


def evidence():
    x = torch.tensor([[1.0 + 2.0**-10]])
    control = torch.tensor([[1.0 - 2.0**-10]])
    safe = torch.tensor([[0.75]])
    assert torch.equal(x.bfloat16(), control.bfloat16())
    low = x.bfloat16().requires_grad_()
    scores = saturated(low)
    (grad,) = torch.autograd.grad((scores[:, 0] - scores[:, 1]).sum(), low)
    high = x.clone().requires_grad_()
    ref_scores = saturated(high)
    (ref_grad,) = torch.autograd.grad((ref_scores[:, 0] - ref_scores[:, 1]).sum(), high)
    assert ref_grad.item() == 0.0
    p = Problem(saturated, x, pick, controls=[safe])
    plan = p.solve()
    output_gate = plan.gated(1.0)
    fitted_gate = plan.fit_gate()
    unseen = [torch.tensor([[1.0 + 2.0**-9]]), control, torch.tensor([[0.8]])]
    assert grad.item() == 0.0 and margin(scores).item() == 32.0
    assert pick(scores).item() != pick(saturated(x)).item()
    assert pick(output_gate(x)).item() != pick(saturated(x)).item()
    result = {
        "x": x.item(),
        "stable_collision": control.item(),
        "reference_logits": saturated(x).tolist(),
        "fast_logits": scores.tolist(),
        "fast_margin": margin(scores).item(),
        "local_vjp": grad.item(),
        "reference_vjp": ref_grad.item(),
        "pre_relu_fast": low.item() - 1.0 - 2.0**-12,
        "pre_relu_reference": x.item() - 1.0 - 2.0**-12,
        "promoted": plan.promoted,
        "monitor": fitted_gate.monitor,
        "threshold": fitted_gate.threshold,
        "unseen": [v.item() for v in unseen],
        "output_gate": evaluate_gate(p, output_gate, unseen, repeats=9),
        "fitted_gate": evaluate_gate(p, fitted_gate, unseen, repeats=9),
    }
    assert result["output_gate"]["misses"] == 1
    assert result["fitted_gate"]["false_triggers"] == 1

    fail = torch.tensor([[1.001, 1.001, 1.001]])
    pair_a = torch.tensor([[1.001, 1.001, 0.5]])
    pair_b = torch.tensor([[0.5, 1.001, 1.001]])
    q = Problem(parity, fail, identity, controls=[pair_a, pair_b])
    residuals = ("sub", "sub_1", "sub_2")
    result["nonmonotone"] = [
        [bool(q.compile(residuals[:k])(*c.args).item()) for c in q.cases]
        for k in range(4)
    ]
    result["with_controls"] = q.solve().promoted
    result["without_controls"] = Problem(parity, fail, identity).solve().promoted
    assert result["nonmonotone"] == [
        [False, False, False],
        [True, True, False],
        [False, False, True],
        [True, False, False],
    ]
    assert result["with_controls"] == residuals
    return result


if __name__ == "__main__":
    print(json.dumps(evidence(), indent=2))

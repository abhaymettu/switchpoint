import pytest
import torch
from cases import Endpoint, Routed, pick, saturated
from counterexample import evidence

import switchpoint as sp


def test_first_order_and_margin_blindness():
    outcome = evidence()
    assert outcome["local_vjp"] == outcome["reference_vjp"] == 0
    assert outcome["pre_relu_fast"] < 0 and outcome["pre_relu_reference"] > 2.0**-11
    assert outcome["fast_margin"] == 32
    assert outcome["output_gate"]["misses"] == 1
    assert outcome["fitted_gate"]["misses"] == 0
    assert outcome["fitted_gate"]["false_triggers"] == 1


def test_gate_on_new_shapes_never_searches(monkeypatch):
    x = torch.tensor([[1.001]])
    p = sp.Problem(
        Routed(), (x, torch.ones(1, 16)), pick, controls=[(x + 1, torch.ones(1, 16))]
    )
    plan = p.solve()
    gate = plan.fit_gate()
    full = plan.fit_gate(fallback="reference")
    whole = p.solve("whole_fp32")
    low = p.solve("fast")
    assert gate.monitor == "sub"
    assert "stem" not in gate.replayed_sites and "body_2" not in gate.replayed_sites

    def forbid(*args, **kwargs):
        raise AssertionError("No search, trace or rebuilding at inference")

    monkeypatch.setattr(p, "solve", forbid)
    monkeypatch.setattr(p.graph, "build", forbid)
    for values, fire in (
        ([1.002, 0.7], True),
        ([0.8, 0.7, 1.25], False),
        ([0.9999], True),
    ):
        args = (torch.tensor(values).reshape(-1, 1), torch.ones(len(values), 16))
        run = gate.run(*args)
        assert run.triggered == fire
        assert torch.equal(run.output, plan(*args) if fire else low(*args))
        assert torch.equal(full(*args), whole(*args) if fire else low(*args))


def test_discovery_does_not_guarantee_generalization():
    def branches(x):
        a = (x[:, 0] - 1.0) > 0
        b = (x[:, 1] - 1.0) > 0
        return a | b

    x = torch.tensor([[1.001, 0.5]])
    unseen = torch.tensor([[0.5, 1.001]])
    p = sp.Problem(branches, x, lambda y: y)
    plan = p.solve()
    assert plan.sufficient and not plan(unseen).item()
    assert not plan.gated(100, monitor="sub")(unseen).item()
    assert plan.gated(100, monitor="sub", fallback="reference")(unseen).item()
    assert sp.solve(branches, x, lambda y: y, examples=[unseen]).promoted == (
        "sub",
        "sub_1",
    )


def test_cost_and_fail_closed_nonfinite():
    x = torch.tensor([[1.0, 0.0]])
    plan = sp.solve(Endpoint(), x, pick)
    gate = plan.gated(0.01, margin_fn=lambda y: float("nan"))
    assert gate.run(x).triggered
    assert sp.break_even(10, 2, 10, 14) == 0.2
    assert sp.break_even(10, 5, 1, 14) < 0
    with pytest.raises(ValueError, match="replay cost"):
        sp.break_even(1, 2, 0, 3)
    with pytest.raises(ValueError, match="nonnegative"):
        plan.gated(-1)
    with pytest.raises(ValueError, match="Unknown monitor"):
        plan.gated(1, monitor="bad")
    with pytest.raises(ValueError, match="margin_fn"):
        sp.margin(torch.tensor([1, 2]))


def test_custom_metric_on_scalar_output():
    x = torch.tensor([[1.001]])
    p = sp.Problem(
        saturated, x, pick, margin_fn=lambda y: (y[..., 1] - y[..., 0]).abs()
    )
    gate = p.solve().gated(32.0)
    assert gate.run(x).triggered


def test_source_band_on_rounding_edges():
    from cases import source_band

    right = torch.tensor(1.0 + 2.0**-8)
    x = torch.cat(
        [
            torch.linspace(0.5, 2.0, 4097),
            torch.stack(
                [
                    torch.nextafter(torch.tensor(1.0), right),
                    right,
                    torch.nextafter(right, torch.tensor(2.0)),
                ]
            ),
        ]
    )
    truth = (x > 1.0) != (x.bfloat16() > 1.0)
    assert torch.equal(source_band(x) == 0, truth)
    assert truth[-3:].tolist() == [True, True, False]

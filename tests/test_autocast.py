"""Integration tests use only the two development slices."""

import json
import subprocess
import sys

import pytest
import torch
from torch import nn

import workloads
from switchpoint import AutocastGraph, AutocastProblem, export_reproducer
from workloads.baselines import predict


@pytest.mark.parametrize("name", workloads.NAMES)
@torch.no_grad()
def test_native_repair(name):
    case, controls = [
        workloads.load(name, split) for split in ("discovery", "controls")
    ]
    problem = AutocastProblem(
        case.model,
        case.example_inputs,
        case.decision_fn,
        controls=[controls.example_inputs],
    )
    plan = problem.solve()
    gate = plan.fit_gate()
    assert gate.runtime is not None
    assert gate.select(plan) is plan.program
    assert (
        gate.select(
            plan, fast_cost=1.0, replay_cost=3.0, static_cost=2.0, trigger_rate=1.0
        )
        is plan.program
    )
    assert (
        gate.select(
            plan, fast_cost=1.0, replay_cost=3.0, static_cost=2.0, trigger_rate=0.1
        )
        is gate.runtime
    )
    if name == "braking":
        assert {"mask": ["transition"], "missed": 0, "regressions": 4} in plan.trials
        assert set(plan.promoted) == {"transition", "head"}
    if name == "retrieval":
        assert plan.promoted == ("encoder", "router")
        assert problem.graph.endpoint == "@bmm"
        assert gate.control_rate < 0.30
    if name == "radio":
        assert plan.minimality == "endpoint"
    frozen = json.loads(json.dumps(gate.config))
    for batch in (case, controls):
        oracle, low = predict(batch, "fp32"), predict(batch, "bf16")
        graph = AutocastGraph(batch.model)
        replay = graph.gate(batch.decision_fn, frozen)
        assert torch.equal(batch.decision_fn(replay(*batch.example_inputs)), oracle)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            assert torch.equal(
                batch.decision_fn(graph.compile()(*batch.example_inputs)), low
            )
            for fn in (plan, graph.compile(plan.promoted), replay):
                assert torch.equal(batch.decision_fn(fn(*batch.example_inputs)), oracle)
            assert torch.is_autocast_enabled("cpu")
        with (
            torch.autocast("cpu", dtype=torch.float16),
            pytest.raises(ValueError, match="dtype"),
        ):
            replay(*batch.example_inputs)


class Functional(nn.Module):
    def forward(self, x):
        return x @ torch.eye(2)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_functional_amp(dtype):
    x = torch.tensor([[1.0, 1.0001], [2.0, 0.0]])

    def decide(y):
        return y.argmax(-1)

    p = AutocastProblem(Functional(), x, decide, fast_dtype=dtype)
    plan = p.solve()
    assert plan.promoted == ("@matmul",)
    with torch.autocast("cpu", dtype=dtype):
        assert plan(x).dtype == torch.float32
        y, mask = plan.fit_gate().runtime.run(x)
        assert mask.tolist() == [True, False]
        assert decide(y).tolist() == [1, 0]
    with pytest.raises(ValueError, match="Unknown AMP"):
        p.graph.compile(["invented"])
    with pytest.raises(ValueError, match="Control"):
        AutocastProblem(Functional(), x, decide, controls=[x], fast_dtype=dtype)


def test_missing_margin_and_identity():
    def decide(y):
        return (y[:, 1] > 1.0).long()

    x = torch.tensor([[1.0, 1.0001]])
    plan = AutocastProblem(Functional(), x, decide).solve()
    assert plan.fit_gate().runtime is None
    clean = AutocastProblem(Functional(), torch.ones_like(x), decide).solve()
    assert clean.promoted == ()
    assert clean.fit_gate().reason == "identity"


def test_native_export(tmp_path):
    case = workloads.load("retrieval")
    p = AutocastProblem(case.model, case.example_inputs, case.decision_fn)
    path = export_reproducer(p.solve(), tmp_path / "repro.py")
    r = subprocess.run(
        [sys.executable, "-I", str(path)],
        capture_output=True,
        check=True,
        cwd=tmp_path,
        timeout=10,
    )
    assert b"verified" in r.stdout

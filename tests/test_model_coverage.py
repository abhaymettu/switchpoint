"""Eager AMP repair contract. Locally generated weights and examples only."""

import subprocess
import sys

import pytest
import torch
from torch import nn

from benchmarks.coverage_models import controls, decide, inputs, model_for
from switchpoint import UnsupportedGraph
from switchpoint.coverage import Call, EagerProblem


@pytest.mark.parametrize("name", ["cnn", "encoder", "lm"])
@torch.no_grad()
def test_surrogate(name, tmp_path):
    model = model_for(name)
    discovery = Call(*inputs(name, 100, 512))
    _, clean = controls(name, model)
    problem = EagerProblem(model, discovery, decide, controls=[Call(*clean)])
    assert problem.cases[0].changed.any()
    assert problem.graph.compile() is problem.graph.original
    if name != "cnn":
        assert problem.graph.names.count("@linear:shared.weight") == 1
        assert "@scaled_dot_product_attention" in problem.graph.names
    if name == "lm":
        assert "@linear:tokens.weight" in problem.graph.names
    plan = problem.solve()
    assert plan.promoted
    for case in problem.cases:
        with problem.amp(False):
            expected = case.call.run(model)
            repaired = case.call.run(plan)
            assert torch.equal(decide(expected), case.reference)
            _assert_same_output(expected, repaired)
        with problem.amp():
            expected = case.call.run(model)
            _assert_same_output(expected, case.call.run(problem.graph.compile()))
            assert torch.equal(decide(case.call.run(plan)), case.reference)
            assert torch.is_autocast_enabled("cpu")
    path = plan.export_reproducer(tmp_path / f"{name}.py")
    result = subprocess.run(
        [sys.executable, "-I", str(path)],
        capture_output=True,
        check=False,
        text=True,
        cwd=tmp_path,
        timeout=45,
    )
    assert result.returncode == 0, result.stderr
    assert "verified" in result.stdout


def _assert_same_output(expected, actual):
    assert type(actual) is type(expected)
    if not torch.is_tensor(expected):
        assert expected.padding == actual.padding
        expected, actual = vars(expected), vars(actual)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


class Tied(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            self.layer.weight.copy_(torch.eye(2))
        self.alias = self.layer

    def forward(self, *, x, twice=True):
        y = self.layer(input=x)
        if twice and x.sum() > 0:
            y = self.alias(y)
        return y


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@torch.no_grad()
def test_kwargs_alias_branch_and_identity(dtype):
    model = Tied()
    x = torch.tensor([[1.0, 1.0001], [3.0, 1.0]])
    clean = {"x": -x[1:], "twice": False}
    p = EagerProblem(model, {"x": x}, decide, controls=[clean], fast_dtype=dtype)
    assert model.training
    assert not model.layer._forward_hooks
    assert p.graph.names == ("@linear:layer.weight",)
    assert p.cases[0].changed.tolist() == [True, False]
    plan = p.solve()
    with p.amp():
        assert plan(x=x).dtype == torch.float32
        assert plan(**clean).dtype == torch.float32
        assert model(x=x).dtype == dtype
    with pytest.raises(ValueError, match="Unknown AMP"):
        p.graph.compile(["other"])
    with pytest.raises(ValueError, match="Control"):
        EagerProblem(model, clean, decide, controls=[{"x": x}], fast_dtype=dtype)
    identity = EagerProblem(model, clean, decide, fast_dtype=dtype).solve()
    assert identity.program is identity.problem.graph.original
    assert identity.promoted == ()


class TwoMargins(nn.Module):
    """The third term follows the caller's AMP policy outside the two sites."""

    def __init__(self):
        super().__init__()
        self.b = nn.Linear(1, 1, bias=False)
        self.a = nn.Linear(1, 1, bias=False)
        with torch.no_grad():
            self.a.weight.fill_(1)
            self.b.weight.fill_(1)

    def forward(self, x):
        b = self.b(x[:, 1:2])
        a = self.a(x[:, :1])
        c = x[:, 2:]
        if torch.is_autocast_enabled(x.device.type):
            c = c.to(torch.get_autocast_dtype(x.device.type))
        return (a.float() + b.float() + c.float())[:, 0]


def test_failed_full_mask_does_not_prune_a_solution():
    d = 2**-10
    x = torch.tensor([[1 + d, 1 - d, 1 + d]])
    p = EagerProblem(TwoMargins(), x, lambda y: y > 3)
    with p.amp():
        assert not p.decide(p.graph.compile(p.graph.names)(x)).item()
    assert p.solve().promoted == ("@linear:a.weight",)


def test_regression_veto_on_discovery_and_controls():
    d = 2**-10
    flip = torch.tensor([[1 + d, 1.0, 1.0]])
    clean = torch.tensor([[1 + d, 1 - d, 1.0]])
    p = EagerProblem(
        TwoMargins(), torch.cat([flip, clean]), lambda y: y > 3, controls=[clean]
    )
    plan = p.solve()
    assert {"mask": ["@linear:a.weight"], "missed": 0, "regressions": 2} in plan.trials
    assert set(plan.promoted) == set(p.graph.names)


def test_unsupported_and_invalid_decision():
    with pytest.raises(ValueError, match="decision"):
        EagerProblem(nn.Identity(), torch.ones(3, 2), lambda y: y)
    with pytest.raises(ValueError, match="FP32"):
        EagerProblem(Tied().half(), {"x": torch.ones(2, 2)}, decide)

    class Ambient(nn.Module):
        def forward(self, x):
            return x + int(torch.is_autocast_enabled("cpu"))

    problem = EagerProblem(Ambient(), torch.ones(1), lambda y: y > 1)
    with pytest.raises(UnsupportedGraph, match="No eager repair"):
        problem.solve()


def test_fp32_only_branch_must_also_be_repaired():
    class Router(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate = nn.Linear(2, 2, bias=False)
            self.chosen = nn.Linear(2, 2, bias=False)
            with torch.no_grad():
                self.gate.weight.copy_(torch.eye(2))
                self.chosen.weight.copy_(torch.eye(2))

        def forward(self, x):
            scores = self.gate(x)
            if scores[0, 1] > scores[0, 0]:
                return self.chosen(x)
            return x.flip(1)

    x = torch.tensor([[1.0, 1.001]])
    p = EagerProblem(Router(), x, decide)
    plan = p.solve(exact_limit=1)
    assert set(plan.promoted) == {"@linear:chosen.weight", "@linear:gate.weight"}
    with p.amp():
        assert decide(plan(x)).item() == 1


def test_in_place_input_is_private_during_search():
    class Shift(nn.Module):
        def forward(self, x):
            return x.add_(1) @ torch.eye(2)

    x = torch.tensor([[0.0, 0.001]])
    expected = x.clone()
    problem = EagerProblem(Shift(), x, decide)
    plan = problem.solve()
    assert torch.equal(x, expected)
    assert plan.promoted == ("@matmul",)
    with problem.amp():
        assert decide(plan(x)).item() == 1
    torch.testing.assert_close(x, expected + 1, rtol=0, atol=0)


def test_unexecutable_singleton_does_not_poison_later_masks():
    class MustMatch(nn.Module):
        def __init__(self):
            super().__init__()
            self.left = nn.Linear(2, 2, bias=False)
            self.right = nn.Linear(2, 2, bias=False)
            with torch.no_grad():
                self.left.weight.copy_(torch.eye(2))
                self.right.weight.copy_(torch.eye(2))

        def forward(self, x):
            a = self.left(x)
            b = self.right(x)
            if a.dtype != b.dtype:
                raise RuntimeError("Expected matching dtypes")
            return a + b

    p = EagerProblem(MustMatch(), torch.tensor([[1.0, 1.001]]), decide)
    plan = p.solve()
    assert len(plan.promoted) == 2
    assert sum("error" in t for t in plan.trials) == 2
    assert not torch.is_autocast_enabled("cpu")


def test_partial_batch_rejected_even_if_position_ids_broadcast():
    x = torch.randn(3, 2, requires_grad=True) * 2
    kw = {"position_ids": torch.arange(2)[None], "x": x}

    class Net(nn.Module):
        def forward(self, x, position_ids):
            return x + position_ids

    with pytest.raises(ValueError, match="per row"):
        EagerProblem(Net(), kw, lambda y: y[:1].argmax(-1))
    assert EagerProblem(Net(), kw, decide).solve().promoted == ()


def test_observer_drift_fails_closed():
    class Sensitive(nn.Module):
        def forward(self, x):
            if torch.overrides.has_torch_function((x,)):
                return x + 1
            return x

    with pytest.raises(UnsupportedGraph, match="observation changed"):
        EagerProblem(Sensitive(), torch.ones(2, 2), decide)

"""Public AMP entry point, including fallback without changing request shape."""

import pytest
import torch
from torch import nn

from benchmarks.coverage_models import ModelOutput, decide, inputs, model_for
from switchpoint import AutocastProblem, Call, EagerProblem, autocast_problem


@pytest.mark.parametrize("inplace", [False, True])
def test_two_discovery_requests_and_strict_control(inplace):
    model = nn.Sequential(nn.ReLU(inplace=inplace), nn.Linear(2, 2, bias=False))
    model[1].weight.data.copy_(torch.eye(2))
    a = torch.tensor([[2.0, -1.0]])
    b = torch.tensor([[1.0, 1.001], [2.0, 1.0]])
    p = autocast_problem(model, a, decide, examples=iter([b]))
    assert isinstance(p, EagerProblem if inplace else AutocastProblem)
    assert p.cases[1].changed.tolist() == [True, False]
    plan = p.solve()
    assert len(plan.promoted) == 1
    with p.amp():
        assert decide(plan(b)).tolist() == [1, 0]
    assert a.tolist() == [[2.0, -1.0]]
    with pytest.raises(ValueError, match="Control"):
        autocast_problem(model, a, decide, controls=[b])


@pytest.mark.parametrize("name", ["cnn", "encoder", "lm"])
def test_automatic_eager_routing(name):
    args, kwargs = inputs(name, 55, 8)
    batch = Call(args, kwargs) if kwargs else args
    problem = autocast_problem(model_for(name), batch, decide)
    assert isinstance(problem, EagerProblem)
    plan = problem.solve()
    with problem.amp():
        assert torch.equal(decide(plan(*args, **kwargs)), problem.cases[0].reference)


def test_python_branch_with_mapping():
    class Branch(nn.Module):
        def forward(self, x):
            return x if x.sum() > 0 else -x

    for x in (torch.ones(2, 3), {"x": torch.ones(2, 3)}):
        p = autocast_problem(Branch(), x, decide)
        assert isinstance(p, EagerProblem)
        assert p.solve().promoted == ()


def test_structured_result():
    class Structured(nn.Module):
        def forward(self, x):
            return ModelOutput(x, (x,), False)

    p = autocast_problem(Structured(), torch.ones(2, 3), decide)
    assert isinstance(p, EagerProblem)
    assert p.forwards == 4 + p.fx_forwards


def test_trace_changes_result_only_on_second_request():
    class Unfaithful(nn.Module):
        def forward(self, x):
            return x if isinstance(x, torch.fx.Proxy) else x.abs()

    x = torch.ones(2, 3)
    p = autocast_problem(Unfaithful(), x, decide, examples=[-x])
    assert isinstance(p, EagerProblem)
    assert p.fx_forwards == 6
    assert p.forwards == 14


def test_functional_mutation_keeps_original_calibration():
    class Mutate(nn.Module):
        def forward(self, x):
            return x.add_(1)

    x = torch.zeros(2, 3)
    p = autocast_problem(Mutate(), x, decide)
    assert isinstance(p, EagerProblem)
    assert not x.any()


def test_augmented_assignment_is_not_a_pure_fx_add():
    class Alias(nn.Module):
        def forward(self, x):
            y = x
            x += 1
            return y

    x = torch.zeros(2, 3)
    p = autocast_problem(Alias(), x, decide)
    assert isinstance(p, EagerProblem)
    assert not x.any()

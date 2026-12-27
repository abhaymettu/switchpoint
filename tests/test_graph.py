import pytest
import torch
from cases import Endpoint, pick
from torch import nn

import switchpoint as sp


@pytest.mark.parametrize(
    "fast,eps", [(torch.bfloat16, 2.0**-10), (torch.float16, 2.0**-13)]
)
@pytest.mark.parametrize("reference", [torch.float32, torch.float64])
def test_function_multiarg_fast_and_reference(fast, eps, reference):
    def compare(x, offset):
        return x - offset

    x = torch.tensor([1.0 + eps], dtype=torch.float64)
    y = torch.ones_like(x)
    p = sp.Problem(
        compare, (x, y), lambda z: z > 0, reference_dtype=reference, fast_dtype=fast
    )
    assert p.solve("fast")(x, y).dtype == fast
    plan = p.solve()
    assert plan.sufficient and plan.promoted == ("sub",)
    assert plan(x, y).dtype == reference
    assert plan.decision(x, y).item()


def test_intermediate_tap_preserves_original_output():
    class Hidden(Endpoint):
        def forward(self, x):
            return self.head(self.features(x)).sum(dim=-1)

    x = torch.tensor([[1.0, 0.0]])
    p = sp.Problem(Hidden(), x, pick, tap="head")
    assert p.cases[0].changed
    plan = p.solve()
    assert plan.sufficient and plan.promoted == ("head",)
    assert plan(x).shape == (1,) and plan(x).dtype == torch.bfloat16
    assert plan.decision(x).item() == 1
    assert plan.gated(0.01).run(x).observed.argmax().item() == 1


def test_topk_and_integer_index():
    def pipeline(x, index):
        scores = x.index_select(1, index) - 1.0
        return scores.topk(1, dim=-1).indices

    x = torch.tensor([[1.0, 1.001, 1.0005]])
    index = torch.tensor([0, 1])
    p = sp.Problem(pipeline, (x, index), lambda y: y)
    plan = p.solve()
    assert p.cases[0].changed and plan.sufficient
    assert plan(x, index).dtype == torch.long and plan(x, index).item() == 1
    assert p.diagnostics[0][-1].discrete_flips == 1


def test_shared_module_calls_can_have_independent_precision():
    class Tied(nn.Module):
        def __init__(self):
            super().__init__()
            self.a = Endpoint().head

        def forward(self, x, y):
            return self.a(x), self.a(y)

    x = torch.tensor([[1.0, 0.0]])
    y = torch.tensor([[1.0, 1.0]])
    p = sp.Problem(
        Tied(), (x, y), lambda t: pick(t[0]), margin_fn=lambda t: sp.margin(t[0])
    )
    plan = p.solve()
    assert plan.promoted == ("a",)
    left, right = plan(x, y)
    assert left.dtype == torch.float32 and right.dtype == torch.bfloat16
    assert plan.sufficient and p.solve("selective_output_recompute").sufficient is False
    assert plan.gated(0.1).run(x, y).triggered


def test_get_attr_and_shape_value():
    class Parameters(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.tensor([[1.0, 1.001]]))

        def forward(self, x):
            return x.reshape(x.shape[0], -1) @ self.weight

    x = torch.ones(1, 1, 1)
    plan = sp.solve(Parameters(), x, pick)
    assert plan.sufficient and plan.promoted == ("matmul",)
    assert plan.decision(x.expand(5, 1, 1)).tolist() == [1] * 5


def test_explicit_cast_is_not_erased():
    def function(x):
        y = x.float()
        return y - 1.0

    x = torch.tensor([1.001])
    p = sp.Problem(function, x, lambda y: y > 0)
    assert p.solve("fast")(x).dtype == torch.float32
    assert p.cases[0].changed and p.solve().sufficient


def test_reject_untraceable_or_mutating_computation():
    def dynamic(x):
        return x + 1 if x.sum() > 0 else x - 1

    def inplace(x):
        return x.add_(1)

    x = torch.ones(1)
    with pytest.raises(sp.UnsupportedGraph, match="FX could not trace"):
        sp.Problem(dynamic, x, lambda y: y)
    with pytest.raises(sp.UnsupportedGraph, match="Mutation"):
        sp.Problem(inplace, x, lambda y: y)
    assert x.item() == 1
    with pytest.raises(ValueError, match="Unknown tap"):
        sp.Problem(Endpoint(), x, pick, tap="missing")
    with pytest.raises(ValueError, match="bfloat16"):
        sp.Problem(Endpoint(), x, pick, fast_dtype=torch.float32)


def test_raw_view_egress_and_dict():
    def pipeline(x):
        return {"features": x.view(-1), "other": x.sum()}

    x = torch.tensor([[1.0, 1.001]])
    p = sp.Problem(pipeline, x, lambda y: y["features"].argmax())
    assert p.cases[0].changed
    plan = p.solve()
    assert plan.sufficient and plan(x)["features"].dtype == torch.float32
    assert plan(x)["other"].dtype == torch.bfloat16


def test_boolean_and_is_pure_and_scoreless_baseline_explicit():
    def intersect(x):
        return ((x - 1.0) > 0) & (x < 2.0)

    x = torch.tensor([1.001])
    p = sp.Problem(intersect, x, lambda y: y)
    assert p.solve().sufficient
    baseline = p.solve("selective_output_recompute")
    assert (
        baseline.triggered == (True,) and baseline.report()["unconditional_no_margin"]
    )


def test_views_only():
    x = torch.tensor([[1.0, 1.001]])
    plan = sp.solve(lambda x: x.reshape(-1), x, torch.argmax)
    assert plan.sufficient and plan.problem.cases[0].changed


def test_tap_raw_input_and_rebuild_mask():
    x = torch.tensor([[1.0, 1.001]])
    p = sp.Problem(lambda x: x.sum(), x, pick, tap="x")
    assert p.cases[0].changed and p.solve().sufficient
    assert torch.equal(p.compile(p.solve().promoted)(x), p.solve()(x))
    with pytest.raises(ValueError, match="Unknown precision sites"):
        p.compile(("ghost",))


def test_raw_tap_return_is_the_same_tensor_in_the_repaired_graph():
    x = torch.tensor([[1.0, 1.001]])
    p = sp.Problem(lambda x: x, x, pick, tap="x")
    plan = p.solve()
    assert pick(plan(x)).item() == plan.decision(x).item() == 1

import random
from itertools import combinations
from types import SimpleNamespace

import pytest
import torch
from cases import Endpoint, Routed, identity, parity, pick

import switchpoint as sp
from switchpoint.search import ddmin, search, shrink


def test_all_methods_and_two_site_repair():
    model = Routed()
    args = (torch.tensor([[1.001]]), torch.ones(1, 16))
    control = (torch.tensor([[0.8]]), args[1])
    p = sp.Problem(model, args, pick, controls=[control])
    plans = {m: p.solve(m) for m in sp.METHODS}
    for name, plan in plans.items():
        row = plan.report()
        assert row["preserved"] == row["controls"] == 1
        assert row["changed"] == 1
        assert plan.sufficient == (
            name not in {"fast", "final_op_promotion", "selective_output_recompute"}
        )
        assert row["discovery"]["backwards"] == 0
    target = plans["switchpoint_targeted"]
    assert target.promoted == ("router", "sub")
    assert target.minimality == "inclusion-minimal"
    assert target.decision(*args).item() == 1
    assert plans["ddmin_search"].promoted == target.promoted
    assert (
        target.discovery.search_forwards
        < plans["polygraphy_search"].discovery.search_forwards
    )
    contiguous = plans["polygraphy_prefix_suffix"]
    assert contiguous.promoted == p.graph.names[: len(contiguous.promoted)]
    assert len(contiguous.promoted) > len(target.promoted)
    assert all(
        t.promoted
        in (p.graph.names[: len(t.promoted)], p.graph.names[-len(t.promoted) :])
        for t in contiguous.trials
    )
    for i in range(len(target.promoted)):
        subset = target.promoted[:i] + target.promoted[i + 1 :]
        assert pick(p.graph.build(subset)(*args)).item() == 0
    assert any(row.discrete_flips for row in p.diagnostics[0])
    assert any(row.fast_gap == 0 and row.reference_gap > 0 for row in p.diagnostics[0])
    assert "switchpoint" not in target.program.code
    assert "float32" in target.program.code and "bfloat16" in target.program.code
    assert model.training and model.router.weight.dtype == torch.float32


def test_endpoint_first_and_cached_hidden_state():
    x = torch.tensor([[1.0, 0.0]])
    control = torch.tensor([[1.0, 1.0]])
    p = sp.Problem(Endpoint(), x, pick, controls=[control])
    assert p.solve().promoted == ("head",)
    assert p.solve().trials[0].promoted == ("head",)
    gate = p.solve("selective_output_recompute")
    assert gate.sufficient and gate.triggered == (True, False)
    assert gate.runtime.frontier == ("features",)
    assert gate.runtime.replayed_sites == ("head",)
    assert "features(" not in gate.runtime.replay.code
    assert gate.decision(x).item() == 1
    assert p.solve("final_op_promotion").sufficient


def test_nonmonotone_control_constraint():
    x = torch.tensor([[1.001, 1.001, 1.001]])
    a = torch.tensor([[1.001, 1.001, 0.8]])
    b = torch.tensor([[0.8, 1.001, 1.001]])
    single = sp.solve(parity, x, identity)
    assert len(single.promoted) == 1
    assert single.decision(a).item() or single.decision(b).item()
    p = sp.Problem(parity, x, identity, controls=[a, b])
    plan = p.solve()
    assert plan.sufficient and plan.promoted == ("sub", "sub_1", "sub_2")
    assert [bool(p.graph.build(plan.promoted[:k])(x).item()) for k in range(4)] == [
        False,
        True,
        False,
        True,
    ]
    assert any(t.passes[0] and not all(t.passes) for t in plan.trials)
    assert p.solve(exact_limit=2).minimality == "one-deletion-minimal"
    with pytest.raises(ValueError, match="already flips"):
        sp.Problem(parity, x, identity, controls=[x])


def test_identity_when_already_correct_and_validation():
    x = torch.tensor([[1.0, 1.0]])
    p = sp.Problem(Endpoint(), x, pick)
    plan = p.solve()
    assert plan.promoted == () and plan.sufficient and not plan.trials
    assert not plan.report()["changed"]
    with pytest.raises(ValueError, match="Empty repair"):
        plan.gated(0.01)
    with pytest.raises(ValueError, match="Unknown method"):
        p.solve("unknown")
    with pytest.raises(ValueError, match="positive"):
        p.solve(exact_limit=0)


@pytest.mark.parametrize(
    "size, limit, solver_cap, direct_cap",
    [
        (4, 10, True, True),
        (5, 10, False, True),
        (6, 6, False, True),
        (7, 10, False, False),
        (4, 3, False, False),
    ],
)
def test_subset_proof_caps(size, limit, solver_cap, direct_cap):
    sites = tuple(range(size))
    graph = SimpleNamespace(names=sites, ancestors=sites, endpoint=None)
    seen = set()

    def check(mask):
        seen.add(mask)
        return mask == sites

    for solve, exhaustive in (
        (
            lambda: search(graph, "switchpoint_targeted", check, sites, limit),
            solver_cap,
        ),
        (lambda: shrink(sites, check, limit), direct_cap),
    ):
        seen.clear()
        mask, label = solve()
        assert mask == sites
        assert label == ("inclusion-minimal" if exhaustive else "one-deletion-minimal")
        assert set(combinations(sites, size - 1)) <= seen
        assert (len(seen - {sites}) == 2**size - 1) == exhaustive


def test_shrinking_without_monotonicity_property():
    rng = random.Random(26)
    universe = tuple(range(6))
    subsets = [frozenset(s) for k in range(7) for s in combinations(universe, k)]
    for _ in range(100):
        successes = {s for s in subsets if s and rng.random() < 0.18}
        successes.add(frozenset(universe))

        def check(mask, successes=successes):
            return frozenset(mask) in successes

        selected, label = shrink(universe, check, 10)
        assert label == "inclusion-minimal"
        assert check(selected)
        assert not any(s < frozenset(selected) for s in successes)
        reduced = ddmin(universe, check)
        assert check(reduced)
        assert all(not check(set(reduced) - {n}) for n in reduced)

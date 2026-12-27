"""Synthetic CPU regressions for search, native AMP and row replay."""

import json
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from switchpoint import AutocastGraph, AutocastProblem, Problem
from switchpoint.autocast import _risk
from switchpoint.diagnostics import Difference, ranking
from switchpoint.search import shrink


@pytest.mark.parametrize("method", ["ddmin_search", "polygraphy_prefix_suffix"])
def test_rivals_only_probe_tap_ancestors(method):
    def model(x):
        unused = x.sin()
        tap = (x * 1.0) - 1.0
        return unused + tap.cos()

    problem = Problem(model, torch.tensor([[1.001]]), lambda y: y > 0, tap="sub")
    plan = problem.solve(method)
    assert plan.sufficient and plan.trials
    assert problem.graph.ancestors < set(problem.graph.names)
    assert all(set(t.promoted) <= problem.graph.ancestors for t in plan.trials)


def test_shrink_bounds_proof_and_revisits_deletions():
    probes = set()
    mask = tuple(range(7))

    def check(trial):
        probes.add(trial)
        return trial == mask

    result, proof = shrink(mask, check, 10)
    print("shrink7", len(probes), proof)
    assert result == mask and proof == "one-deletion-minimal"
    assert len(probes) <= 2 * len(mask)
    assert all(mask[:i] + mask[i + 1 :] in probes for i in range(len(mask)))
    # Removing 2 makes the previously failed removal of 0 possible.
    assert shrink((0, 1, 2), lambda m: m in {(0, 1), (1,)}, 1)[0] == (1,)
    assert shrink((0,), lambda m: not m, 1)[0] == ()


def test_rank_reaches_all_producers_through_deep_fan_in():
    parents = {
        "decoy": (),
        "a": (),
        "b": (),
        "c": (),
        "join": ("a", "b", "c"),
        "hidden": ("join",),
        "decision": ("hidden",),
    }
    graph = SimpleNamespace(
        names=tuple(parents),
        ancestors=set(parents),
        sites={n: SimpleNamespace(parents=p) for n, p in parents.items()},
    )
    rows = [
        Difference("decision", "gt", 0, 0, None, None, 0, 0, 1),
        Difference("decoy", "add", 0.1, 0.1, 1, 1, 0, 0, 0),
    ]
    assert ranking(graph, [rows])[-1] == "decoy"


def _parity7(x):
    result = (x[:, 0] - 1.0) > 0
    for i in range(1, 7):
        result = result ^ ((x[:, i] - 1.0) > 0)
    return result


def _branches(x):
    return torch.stack([((x[:, i] * 1.0) - 1.0) > 0 for i in range(4)], dim=1)


def _deep(x):
    for _ in range(7):
        x = x * 1.0
    return (x - 1.0) > 0


@pytest.mark.parametrize("fn,width", [(_parity7, 7), (_branches, 4), (_deep, 1)])
def test_forwards_vs_fair_ddmin(fn, width):
    x = torch.full((1, width), 1.001)
    controls = []
    if fn is _parity7:
        for i in range(width - 1):
            pair = torch.zeros_like(x)
            pair[:, i : i + 2] = x[:, i : i + 2]
            controls.append(pair)
    p = Problem(fn, x, lambda y: y, controls=controls)
    plan, rival = p.solve(), p.solve("ddmin_search")
    ours, theirs = (q.discovery.search_forwards for q in (plan, rival))
    print(fn.__name__, "targeted", ours, "ddmin", theirs, "mask", plan.promoted)
    assert set(p.graph.names) == p.graph.ancestors
    assert plan.sufficient and rival.sufficient
    assert len(plan.promoted) <= len(rival.promoted)
    assert ours <= theirs
    assert plan.minimality == "one-deletion-minimal"
    for name in plan.promoted:
        program = p.compile(set(plan.promoted) - {name})
        assert any(not torch.equal(program(y), fn(y)) for y in (x, *controls))


def _linear(width=2, dtype=torch.float32):
    layer = nn.Linear(width, width, bias=False, dtype=dtype)
    with torch.no_grad():
        layer.weight.copy_(torch.eye(width, dtype=dtype))
    return layer


def test_native_search_avoids_powerset():
    model = nn.Sequential(*(_linear() for _ in range(7)))
    x = torch.tensor([[1.0, 1.001]])
    p = AutocastProblem(model, x, lambda z: z.argmax(-1))
    plan, rival = p.solve(), p.solve("ddmin")
    print("native7", len(plan.trials), len(rival.trials))
    assert plan.promoted == rival.promoted == p.graph.names
    assert len(plan.trials) <= len(rival.trials)
    assert plan.minimality == "one-deletion-minimal"


def _rank_risk(z):
    config = {
        "taps": [["score", "rank", -1]],
        "thresholds": [0.0],
        "eps": torch.finfo(torch.bfloat16).eps,
    }
    return _risk([z], config)


def test_masked_runners_and_nonfinite_winners():
    inf = torch.inf
    z = torch.tensor(
        [
            [-inf, 2, -inf],
            [-inf, -inf, -inf],
            [inf, 0, 1],
            [float("nan"), 1, 2],
            [1, 1, -inf],
        ]
    )
    assert _rank_risk(z).tolist() == [False, True, True, True, True]


def test_guard_is_translation_invariant():
    z = torch.tensor([[1.0, 0.5, 0.0], [1.0, 1.0, 0.0], [0.5, 0.0, -torch.inf]])
    assert _rank_risk(z).tolist() == [False, True, False]
    assert torch.equal(_rank_risk(z), _rank_risk(z - 100.0))


def test_double_weights_and_inputs_preserved():
    model = nn.Sequential(_linear(dtype=torch.float64))
    x = torch.tensor([[1.0, 1.0 + 2**-40]], dtype=torch.float64)
    graph = AutocastGraph(model)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        y = graph.compile(graph.names)(x)
    assert y.dtype == x.dtype and torch.equal(y, x)


@pytest.mark.parametrize(
    "decide",
    [
        lambda y: torch.gt(y[:, 1], 1.0),
        lambda y: y[:, 1] > 1.0,
        lambda y: (-y).argmin(-1),
        lambda y: y.max(dim=-1).indices,
        lambda y: torch.topk(y, 2, dim=1).indices,
        lambda y: y.unsqueeze(1).argmax(2),
    ],
)
def test_discrete_score_sites(decide):
    # The top-1 gap is large. Top-2 membership changes at the second boundary.
    x = torch.tensor([[1.0, 1.001, 3.0], [0.0, 2.0, 4.0]])
    if torch.equal(decide(x), decide(x.bfloat16())):
        x[0, 2] = 0.0
    assert not torch.equal(decide(x), decide(x.bfloat16()))
    p = AutocastProblem(nn.Sequential(_linear(3)), x, decide)
    gate = p.solve().fit_gate()
    assert gate.runtime is not None, gate.reason
    replay = p.graph.gate(decide, json.loads(json.dumps(gate.config)))
    with p.amp():
        result, mask = replay.run(x)
    assert mask.tolist() == [True, False]
    assert torch.equal(decide(result), decide(x))


def test_static_mode_uses_full_batch_without_nonzero(monkeypatch):
    x = torch.tensor([[1.0, 1.001], [2.1, 0.0]])
    p = AutocastProblem(nn.Sequential(_linear()), x, lambda y: y.argmax(-1))
    plan = p.solve()
    gate = plan.fit_gate(sync_mode="static")
    assert gate.runtime is not None
    replay = p.graph.gate(p.decide, json.loads(json.dumps(gate.config)))

    def forbidden(*args, **kwargs):
        pytest.fail("static replay synchronized to get selected rows")

    monkeypatch.setattr(torch.Tensor, "nonzero", forbidden)
    monkeypatch.setattr(torch.Tensor, "item", forbidden)
    with p.amp():
        out, mask = replay.run(x)
    assert mask.tolist() == [True, False]
    assert torch.equal(out[0], x[0]) and torch.equal(out[1], x[1].bfloat16().float())
    assert (
        gate.select(plan, fast_cost=1, replay_cost=3, static_cost=2, trigger_rate=0)
        is plan.program
    )
    with pytest.raises(ValueError, match="sync_mode"):
        plan.fit_gate(sync_mode="bad")


def test_explicit_dynamic_replay_without_controls():
    x = torch.tensor([[1.0, 1.001]])
    p = AutocastProblem(nn.Sequential(_linear()), x, lambda z: z[:, 1] > 1.0)
    plan = p.solve()
    assert plan.fit_gate().reason == "no unchanged rows to validate selective replay"
    gate = plan.fit_gate(sync_mode="dynamic")
    with p.amp():
        result, mask = gate.runtime.run(x)
    assert mask.tolist() == [True] and p.decide(result).tolist() == [True]


def test_no_discrete_site_reports_reason():
    x = torch.tensor([[1.0, 1.001], [1.0, 2.0]])
    p = AutocastProblem(nn.Sequential(_linear()), x, lambda z: (z * 1000).long())
    plan = p.solve()
    assert plan.promoted
    choice = plan.fit_gate()
    assert choice.runtime is None and choice.reason == "no discrete margin"


def test_tensor_threshold_and_structured_static_replay():
    class Pair(nn.Module):
        def __init__(self):
            super().__init__()
            self.projection = _linear()

        def forward(self, x, threshold):
            return self.projection(x), threshold

    x = torch.tensor([[1.0, 1.001], [1.0, 4.15]])
    t = torch.tensor([1.0, 3.0])
    p = AutocastProblem(Pair(), (x, t), lambda pair: torch.gt(pair[0][:, 1], pair[1]))
    choice = p.solve().fit_gate(sync_mode="static")
    assert choice.runtime is not None, choice.reason
    with p.amp():
        result, mask = choice.runtime.run(x, t)
    assert mask.tolist() == [True, False]
    assert torch.equal(result[1], t)
    assert torch.equal(p.decide(result), p.decide((x, t)))


def test_explicit_small_proof_vs_automatic_bound():
    from switchpoint.search import search

    sites = tuple(range(6))
    graph = SimpleNamespace(names=sites, ancestors=set(sites), endpoint=None)

    def check(mask):
        return mask == sites or mask == (3, 5)

    assert shrink(sites, check, 6) == ((3, 5), "inclusion-minimal")
    assert search(graph, "switchpoint_targeted", check, sites, 10) == (
        sites,
        "one-deletion-minimal",
    )


def test_four_parent_join_requires_each_branch():
    def join(x):
        branches = [x[:, i] * 1.0 for i in range(4)]
        return (torch.stack(branches, dim=1).sum(1) - 4.0) > 0

    examples = tuple(row.unsqueeze(0) for row in 1.0 + torch.eye(4) * 0.001)
    p = Problem(join, examples[0], lambda y: y, examples=examples[1:])
    assert len(p.graph.sites["stack"].parents) == 4
    target, rival = p.solve(), p.solve("ddmin_search")
    assert target.sufficient and rival.sufficient
    assert target.promoted == rival.promoted
    counts = [q.discovery.search_forwards for q in (target, rival)]
    print("join4 targeted", counts[0], "ddmin", counts[1], "mask", target.promoted)
    assert counts[0] <= counts[1]

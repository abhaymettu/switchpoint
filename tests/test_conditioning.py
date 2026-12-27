"""Synthetic, model-independent tests. No index, gallery or archived data."""

import json

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from switchpoint import AutocastGraph, AutocastProblem, UnsupportedGraph
from switchpoint.conditioning import ConditionedGate, fit_conditioning


def choose(z):
    return z.argmax(-1)


class Project(nn.Module):
    def __init__(self, variant="unit", scale=1.0):
        super().__init__()
        self.variant = variant
        self.a = nn.Linear(3, 2, bias=False)
        self.a.weight = nn.Parameter(
            torch.tensor([[scale, 0.0, 0.0], [0.0, scale, 0.0]])
        )
        self.ln = nn.LayerNorm(2)
        self.rms = nn.RMSNorm(2)

    def forward(self, x):
        if self.variant == "divide":
            h = x @ self.a.weight.T
            return h / h.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        if self.variant == "linalg":
            h = torch.mm(x, self.a.weight.t())
            return torch.div(h, torch.linalg.vector_norm(h, dim=1, keepdim=True))
        if self.variant == "layer":
            return self.ln(self.a(x))
        if self.variant == "rms":
            return self.rms(self.a(x))
        if self.variant == "functional":
            return F.layer_norm(F.linear(x, self.a.weight), (2,))
        if self.variant == "functional_rms":
            return F.rms_norm(torch.matmul(x, self.a.weight.T), (2,))
        if self.variant == "unmatched":
            h = self.a(x)
            return h / x.norm(dim=-1, keepdim=True)
        if self.variant == "wrong_axis":
            return F.normalize(self.a(x), dim=0)
        return F.normalize(self.a(x), dim=-1)


def calibration(model):
    # First input rounds to a tie. Include ordinary controls with nonzero
    # quantization residuals to identify a reference scale for both probes.
    discovery = torch.tensor([[1.0, 1.001, 0.0], [1.001, 0.0, 0.0]])
    controls = torch.tensor([[0.2, 1.12, 0.0], [1.15, 0.0, 0.1]])
    problem = AutocastProblem(model, discovery, choose, controls=[controls])
    choice = problem.solve().fit_gate()
    assert choice.config, choice.reason
    return problem, choice.config


@pytest.mark.parametrize(
    "variant",
    ["unit", "layer", "rms", "functional", "functional_rms", "divide", "linalg"],
)
def test_detects_real_ancestor_and_uses_centered_norm_for_layer_norm(variant):
    p, cfg = calibration(Project(variant))
    gate = fit_conditioning(p, cfg)
    assert gate.paths == [[0]]
    x = torch.tensor([[3.0, 4.0, 12.0], [1.0, 1.0, 0.0]])
    with p.amp():
        _, _, (k,) = gate.observe(x)
        out, mask = gate.run(x)
    centered = variant in {"layer", "functional"}
    assert k[0].item() == pytest.approx(13 / (0.5**0.5 if centered else 5))
    assert bool(k[1].isinf()) == centered
    assert mask[1]
    assert torch.equal(choose(out), choose(p.graph.original(x)))


@pytest.mark.parametrize("mechanism", ["spectral", "residual"])
def test_frozen_transfer_dyadic_scales_singularities_and_dynamic_rows(mechanism):
    p, cfg = calibration(Project())
    gate = fit_conditioning(p, cfg, mechanism=mechanism)
    frozen = json.loads(json.dumps(gate.config))
    x = torch.tensor(
        [[1.0, 1.001, 0.0], [2.0, 0.0, 0.0], [0.0, 0.0, 3.0], [0.0011, 0.0021, 6.0]]
    )
    ref = p.graph.original(x)
    assert torch.equal(gate(x), ref)
    with p.amp():
        out, mask = gate.run(x)
        _, _, (risk,) = gate.observe(x)
        assert mask[:3].tolist() == [True, False, True]
        assert risk[2].isinf()
        assert torch.equal(choose(out), choose(ref))
        assert not gate.run(x[:0])[1].numel()
        for scale in (0.25, 1.0, 4.0, 16.0):
            other = ConditionedGate(AutocastGraph(Project(scale=scale)), choose, frozen)
            y, selected = other.run(x)
            assert torch.equal(selected, mask)
            assert torch.equal(other.observe(x)[2][0], risk)
            assert torch.equal(y, out)
    with (
        torch.autocast("cpu", dtype=torch.float16),
        pytest.raises(ValueError, match="dtype"),
    ):
        gate(x)


def test_wrong_norm_and_wrong_axis_are_not_silent_matches():
    for variant, expected in (("unmatched", "No direct"), ("wrong_axis", "last-axis")):
        graph = AutocastGraph(Project(variant))
        _, taps = graph.observe(choose)
        config = {"mechanism": "spectral", "thresholds": [0.0], "taps": [list(taps[0])]}
        with pytest.raises(UnsupportedGraph, match=expected):
            ConditionedGate(graph, choose, config).observe(torch.ones(4, 3))


class Joined(nn.Module):
    def __init__(self):
        super().__init__()
        self.shared = nn.Linear(3, 2, bias=False)

    def forward(self, x, z):
        left = F.normalize(self.shared(x), dim=-1)
        right = F.normalize(self.shared(z), dim=-1)
        return left, right, left + right, z


def test_no_cross_branch_inflation_and_no_duplicate_gain_on_join():
    graph = AutocastGraph(Joined())

    def decide(pair):
        return torch.stack([choose(s) for s in pair], dim=-1)

    _, taps = graph.observe(decide)
    cfg = {
        "mechanism": "spectral",
        "taps": [list(t) for t in taps],
        "thresholds": [0.0] * 4,
        "medians": [1.0, 1.0],
        "eps": 1 / 128,
    }
    gate = ConditionedGate(graph, decide, cfg)
    assert gate.paths == [[0], [1], [0, 1], []]
    wide = torch.tensor([[1.0, 0.0, 0.0]])
    close = torch.tensor([[1.0, 0.95, 0.0]])
    assert not gate.mask(
        [wide, close, wide, close], [torch.tensor([10.0]), torch.ones(1)]
    ).item()
    assert gate.mask(
        [wide, close, close, wide], [torch.tensor([10.0]), torch.ones(1)]
    ).item()
    # A product would trigger here. The maximum does not.
    assert not gate.mask(
        [wide, wide, close, wide], [torch.tensor([3.0]), torch.tensor([3.0])]
    ).item()


def test_known_failure_of_local_monitor_on_an_unseen_normalized_comparison():
    class Midpoint(Project):
        def forward(self, x):
            z = super().forward(x)
            # A small *downstream* offset favors component 0 on a BF16 tie.
            # Training offset is zero, at test it changes without cancellation.
            return z.float() + x[:, 2:] * torch.tensor([[0.001, 0.0]])

    p, cfg = calibration(Midpoint())
    gate = fit_conditioning(p, cfg)
    query = torch.tensor([[1.0, 1.003, 1.0]])
    assert choose(gate(query)).item() == 1
    with p.amp():
        result, mask = gate.run(query)
        assert not mask.item() and choose(result).item() == 0


class CancellingHead(nn.Module):
    """The projection can be exact while the downstream weights lose bits."""

    def __init__(self):
        super().__init__()
        self.encoder = nn.Linear(4, 4, bias=False)
        self.encoder.weight = nn.Parameter(torch.eye(4))
        self.head = nn.Linear(4, 2, bias=False)
        d = 2.0**-9
        self.head.weight = nn.Parameter(
            torch.tensor([[d, 0, 0, 0], [1 + d, -1, 1 + d, -1]])
        )

    def forward(self, x):
        z = F.normalize(self.encoder(x), dim=-1)
        return self.head(z) * 1024


@pytest.mark.parametrize("mechanism", ["spectral", "residual"])
def test_exact_projection_cannot_certify_a_cancelling_downstream_head(mechanism):
    model = CancellingHead().eval().requires_grad_(False)
    # The discovery row flips on a BF16 tie. Controls ensure a nonzero
    # median for the residual probe, without including the later witness.
    discovery = torch.tensor([[0.0, 0.0, 1.0, 1.0]])
    controls = torch.tensor([[0.0, 0.0, 0.2, 1.12], [1.15, 0.0, 0.1, 0.0]])
    p = AutocastProblem(model, discovery, choose, controls=[controls])
    cfg = p.solve().fit_gate().config
    assert cfg["thresholds"] == [0.0]
    gate = fit_conditioning(p, cfg, mechanism=mechanism)
    x = torch.ones(1, 4)
    assert model(x).tolist() == [[1.0, 2.0]]
    with p.amp():
        assert gate.run(discovery)[1].item()
        _, _, (risk,) = gate.observe(x)
        result, mask = gate.run(x)
    # Both paths normalize to (1/2, ...). In the head 1 + 2^-9 rounds
    # to 1. The wide-looking unit margin now points to the wrong class.
    assert risk.item() == (1.0 if mechanism == "spectral" else 0.0)
    assert not mask.item()
    assert result.tolist() == [[1.0, 0.0]]


def test_spectral_gain_saturates_on_a_harmless_null_component():
    p, cfg = calibration(Project())
    gate = fit_conditioning(p, cfg)
    # Last coordinate is in ker(W). Only the numerator changes. A gain
    # of at least 1/eps covers the entire finite score range.
    x = torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 256.0]])
    with p.amp():
        raw, _, (risk,) = gate.observe(x)
        replayed, mask = gate.run(x)
    assert torch.equal(raw, p.graph.original(x))
    assert torch.equal(replayed, raw)
    assert risk[1] / gate.config["medians"][0] >= 1 / cfg["eps"]
    assert mask.tolist() == [False, True]


def test_wide_power_estimate_is_repeatable_and_does_not_consume_rng(monkeypatch):
    from switchpoint.conditioning import _spectral_norm

    def forbid_svd(*args, **kwargs):
        raise AssertionError("wide matrix used a full SVD")

    monkeypatch.setattr(torch.linalg, "matrix_norm", forbid_svd)
    w = torch.zeros(256, 192)
    w[5, 4] = 7
    state = torch.get_rng_state()
    assert _spectral_norm(w).item() == 7
    assert _spectral_norm(w * 4).item() == 28
    assert _spectral_norm(w * 0).item() == 0
    assert torch.equal(torch.get_rng_state(), state)

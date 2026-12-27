"""Observed failure cases for eager search, FX filtering and replay bands."""

import pytest
import torch
from torch import nn

from switchpoint import AutocastProblem, Call, EagerProblem, autocast_problem
from switchpoint.autocast import _risk


def choose(y):
    return y.argmax(-1)


def identity(width):
    layer = nn.Linear(width, width, bias=False)
    layer.weight = nn.Parameter(torch.eye(width))
    return layer


@pytest.mark.parametrize("rows", [1, 16])
def test_mask_is_not_the_batch(rows):
    class Last(nn.Module):
        def forward(self, x, mask):
            return x[:, -1] + mask.sum() * 0

    x, mask = torch.randn(rows, 6, 8), torch.eye(6)
    request = Call((x, mask)) if rows == 1 else {"mask": mask, "x": x}
    p = EagerProblem(Last(), request, choose)
    assert p.cases[0].changed.shape == (rows,)


def test_identity_never_reruns_empty_mask():
    x = torch.eye(2)
    p = EagerProblem(identity(2), x, choose, examples=[x])
    assert p.solve().promoted == ()
    assert p.forwards == 8


class Chain(nn.Module):
    def __init__(self, nonmonotone):
        super().__init__()
        self.nonmonotone = nonmonotone
        self.layers = nn.ModuleList(
            identity(5) for _ in range(10 if nonmonotone else 20)
        )
        self.head = nn.Linear(5, 2, bias=False)
        self.register_buffer("mix", torch.eye(5))
        with torch.no_grad():
            self.head.weight.copy_(torch.eye(5)[[4, 0]])
            self.layers[0].weight[0, 1] = 0.0035
            self.layers[1].weight[0, 2] = 0.009
            self.mix[3, 0] = 0.0042
            if nonmonotone:
                self.layers[5].weight[0, 3] = 0.0035

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            if self.nonmonotone and i == 5:
                # The out= operation stays outside the intervention set. A
                # full promotion now breaks a row that originally agreed.
                dtype = torch.bfloat16 if torch.is_autocast_enabled("cpu") else x.dtype
                buf = torch.empty_like(x, dtype=dtype)
                x = torch.mm(x.to(dtype), self.mix.to(dtype), out=buf)
            x = layer(x)
        return self.head(x)


@pytest.mark.parametrize("nonmonotone", [False, True])
@torch.no_grad()
def test_early_pair_even_if_full_mask_fails(nonmonotone):
    x = torch.tensor([[1, 1, 1, 0, 1.008], [1, 0, 0, 1, 1.0078125]])
    p = EagerProblem(Chain(nonmonotone), x, choose)
    assert p.cases[0].changed.tolist() == [True, False]
    plan = p.solve()
    assert plan.promoted == ("@linear:layers.0.weight", "@linear:layers.1.weight")
    assert all(t["mask"] for t in plan.trials)
    assert len(plan.trials) < 30
    with p.amp():
        assert choose(plan(x)).tolist() == [1, 0]


@pytest.mark.parametrize("layer", [nn.LSTM, nn.GRU, nn.RNN])
def test_recurrent_layers_are_independently_promotable(layer):
    class Pair(nn.Module):
        def __init__(self):
            super().__init__()
            self.a = layer(8, 8, batch_first=True)
            self.b = layer(8, 8, batch_first=True)

        def forward(self, x):
            return self.b(self.a(x)[0])[0][:, -1]

    # oneDNN's native BF16 LSTM is unavailable on some CPUs.
    with torch.backends.mkldnn.flags(enabled=False), torch.no_grad():
        x = torch.randn(3, 5, 8)
        model = Pair().eval()
        p = EagerProblem(model, x, choose)
        sites = p.graph.names
        assert len(sites) == 2 and sites[0] != sites[1]
        with p.amp():
            y = p.graph.compile(sites)(x)
        assert torch.equal(y, model(x))


@pytest.mark.parametrize("encoder", [False, True])
@pytest.mark.parametrize("factory", [EagerProblem, autocast_problem])
@torch.no_grad()
def test_fused_attention_parity_and_promotion(encoder, factory):
    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.layer = (
                nn.TransformerEncoderLayer(16, 4, 32, batch_first=True)
                if encoder
                else nn.MultiheadAttention(16, 4, batch_first=True)
            )

        def forward(self, x):
            if encoder:
                return self.layer(x)[:, -1]
            return self.layer(x, x, x, need_weights=False)[0][:, -1]

    torch.manual_seed(42)
    x, model = torch.randn(4, 6, 16), Block().eval()
    enabled = torch.backends.mha.get_fastpath_enabled()
    p = factory(model, x, choose)
    assert p.graph.names
    with p.amp():
        y = p.graph.compile(p.graph.names)(x)
        assert torch.equal(p.graph.compile()(x), model(x))
    assert torch.equal(y, model(x))
    assert torch.backends.mha.get_fastpath_enabled() == enabled


@pytest.mark.parametrize("method", ["targeted", "ddmin", "bisect"])
def test_only_decision_ancestors_are_tried(method):
    class Branch(nn.Module):
        def __init__(self):
            super().__init__()
            self.main = nn.Sequential(*(identity(2) for _ in range(14)))
            self.aux = nn.Sequential(*(identity(2) for _ in range(10)))

        def forward(self, x):
            return self.main(x), self.aux(x)

    p = AutocastProblem(Branch(), torch.tensor([[1.0, 1.001]]), lambda y: choose(y[0]))
    plan = p.solve(method)
    assert plan.trials
    assert all(s.startswith("main.") for t in plan.trials for s in t["mask"])


class AddThree(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(*(identity(4) for _ in range(3)))
        with torch.no_grad():
            for i, layer in enumerate(self.layers):
                layer.weight[0, i + 1] = 1

    def forward(self, x):
        return self.layers(x)[:, 0]


def test_multibatch_calibration_pools_every_tap():
    class Pair(nn.Module):
        def __init__(self):
            super().__init__()
            self.a, self.b = AddThree(), AddThree()

        def forward(self, x):
            return self.a(x[:, :4]), self.b(x[:, 4:])

    def decide(y):
        return torch.stack([v > 1000.0 for v in y], -1)

    clean = [1020.0, 0, 0, 0]
    first = torch.tensor([[1000, 0.5, 0, 0] + clean, clean * 2])
    second = torch.tensor([clean + [996, 1.9, 1.9, 1.9]])
    for a, b in [(first, second), (second, first)]:
        p = AutocastProblem(Pair(), a, decide, examples=[b])
        gate = p.solve().fit_gate()
        assert gate.runtime is not None, gate.reason
        assert gate.config["thresholds"] == [0.0, 8.0]


def test_comparison_replays_unseen_flip_at_nonzero_threshold():
    x = torch.tensor([[1000, 0.5, 0, 0], [1020, 0, 0, 0]])
    p = AutocastProblem(AddThree(), x, lambda y: y > 1000.0)
    gate = p.solve().fit_gate()
    query = torch.tensor([[996, 1.9, 1.9, 1.9]])
    with p.amp():
        assert not p.decide(p.graph.original(query)).item()
        y, fired = gate.runtime.run(query)
    assert fired.item() and p.decide(y).item()


def risk(z, kind, spec):
    config = {"taps": [["score", kind, spec]], "eps": 2**-7, "thresholds": [0.0]}
    return _risk([torch.tensor(z, dtype=torch.bfloat16)], config).tolist()


@pytest.mark.parametrize("kind", ["gt", "lt", "ge", "le"])
def test_comparison_scale(kind):
    assert risk([996, 1004, 1200], kind, 1000.0) == [True, True, False]


@pytest.mark.parametrize("kind,spec", [("rank", -1), ("topk", [-1, 2, True, True])])
def test_large_common_offset(kind, spec):
    assert risk([[10048, 9984, 9920]], kind, spec) == [True]


@pytest.mark.parametrize("sentinel", [-1e4, -1e9])
@pytest.mark.parametrize("kind,spec", [("rank", -1), ("topk", [-1, 2, True, True])])
def test_finite_masks_do_not_force_replay(kind, spec, sentinel):
    assert risk([[2, 1, 0, sentinel], [2, 2, 0, sentinel]], kind, spec) == [False, True]


def test_shifted_logits_recover_a_real_flip():
    layers = nn.Sequential(identity(4), identity(4), nn.Linear(4, 2, bias=False))
    with torch.no_grad():
        layers[0].weight[1, 2] = 1
        layers[1].weight[1, 3] = 1
        layers[2].weight.copy_(torch.eye(4)[:2])
    x = torch.tensor([[1.004, 1, 0.003, 0.003], [2.0, 1, 0, 0]])
    p = AutocastProblem(layers, x, choose)
    gate = p.solve().fit_gate()
    query = torch.tensor([[10020.0, 9984, 25, 25]])
    assert choose(layers(query)).item() == 1
    with p.amp():
        assert choose(layers(query)).item() == 0
        y, fired = gate.runtime.run(query)
    assert fired.item() and choose(y).item() == 1

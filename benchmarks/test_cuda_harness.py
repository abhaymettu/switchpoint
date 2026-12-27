from unittest.mock import Mock

import pytest
import torch
from torch import nn

from . import cuda_harness as h
from .cuda_dev import SPLITS, candidates, variants


def test_quantiles_and_comparisons():
    timing = h.summarize(list(range(1, 101)))
    assert timing["p50_ms"] == 50.5
    assert timing["p95_ms"] == pytest.approx(95.05)
    assert timing["iqr_ms"] == 49.5
    rows = {
        k: {"p50_ms": ms, "peak_mib": ms + 1}
        for k, ms in zip(("B0", "B1", "R1"), (2, 6, 3), strict=True)
    }
    h.compare(rows)
    assert rows["R1"]["overhead_vs_B0_pct"] == 50
    assert rows["R1"]["speedup_vs_B1"] == 2
    assert rows["R1"]["peak_delta_vs_B1_mib"] == -3


def test_no_short_runs_or_cpu_timings(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(ValueError):
        h.measure(None, warmup=19)
    with pytest.raises(ValueError):
        h.measure(None, iterations=99)
    with pytest.raises(RuntimeError, match="CUDA"):
        h.measure(None)


def test_event_protocol(monkeypatch):
    calls = []

    class Event:
        def __init__(self, enable_timing):
            assert enable_timing

        def record(self):
            calls.append("event")

        def elapsed_time(self, stop):
            assert calls[-1] == "sync" and isinstance(stop, Event)
            return 2.0

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: calls.append("sync"))
    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(
        torch.cuda, "reset_peak_memory_stats", lambda: calls.append("reset")
    )
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda: 2**20)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 3 * 2**20)
    row = h.measure(lambda _: calls.append("run"))
    assert calls[:20] == ["run"] * 20
    assert calls[220:] == ["sync", "reset"] + ["event", "run", "event"] * 100 + ["sync"]
    assert row["transient_mib"] == 2
    assert row["peak_mib"] == 3
    assert row["p50_ms"] == 2
    result, info = h.discovery(lambda: ("winner", 8, 0))
    assert result == "winner" and info["forward_passes"] == 8
    assert calls[-3:] == ["sync", "reset", "sync"]


def test_realized_gate_rates(monkeypatch):
    check = Mock()

    def gate(i, force):
        check()
        return None, i % 4 == 0 if force is None else force

    def fake_measure(fn, iterations):
        for i in range(iterations):
            fn(i)
        return {}

    monkeypatch.setattr(h, "measure", fake_measure)
    result = h.measure_gate(gate)
    assert result["empirical"]["trigger_rate"] == 0.25
    assert check.call_count == 1400
    for pct in [0, 1, 5, 10, 25, 100]:
        assert result[f"forced_{pct}"]["trigger_rate"] == pct / 100
    with pytest.raises(ValueError, match="forced"):
        h.measure_gate(lambda *_: (None, True))
    with pytest.raises(ValueError, match="multiples"):
        h.measure_gate(gate, iterations=199)


def test_footprint_repeated_layers_and_unsupported_ops():
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.block = nn.Linear(4, 4)
            self.head = nn.Linear(4, 2)

        def forward(self, x):
            return self.head(self.block(self.block(x)))

    model = Model()
    x = torch.ones(3, 4)
    row = h.footprint(model, lambda: model(x), ["block"])
    assert row["stage_flops"] == {"block": 192, "head": 48}
    assert row["promoted_flop_pct"] == 80
    assert not model.block._forward_hooks
    model.head = nn.ReLU()
    row = h.footprint(model, lambda: model(x), ["block"])
    assert row["promoted_flop_pct"] is None


def test_vector_decisions():
    true = torch.tensor([[1, 0], [0, 1]])
    observed = torch.tensor([[1, 0], [1, 0]])
    info = h.fidelity(
        true, observed, torch.tensor([0.0, 2.0]), torch.tensor([1.0, 1.0])
    )
    assert info["matches"] == 1
    assert info["changed"] == [False, True]
    assert info["wilson95"] == pytest.approx([0.0945312, 0.9054688], abs=1e-6)
    assert info["harm_recovered"]["min"] == -1


def test_tf32_restores_on_failure():
    original = torch.backends.cuda.matmul.allow_tf32
    with pytest.raises(ValueError), h.tf32(not original):
        assert torch.backends.cuda.matmul.allow_tf32 != original
        raise ValueError
    assert torch.backends.cuda.matmul.allow_tf32 == original


def test_development_variants():
    assert SPLITS == ("discovery", "controls")
    model = nn.Module()
    model.transition = nn.Linear(4, 4)
    model.head = nn.Linear(4, 2)
    choices = dict(variants(model))
    assert choices["R1"] == ("head",)
    assert choices["transition"] == ("transition",)

    def row(broken):
        return {
            "methods": {
                k: {"promoted": v, "matches": int(k != broken)}
                for k, v in choices.items()
            }
        }

    assert candidates([row(None), row("transition")]) == [
        "transition",
        "transition+head",
    ]


def test_crossing_needs_repeat_agreement():
    from .cuda_dev import crossing_pairs

    rows = [
        {
            "name": "x",
            "batch": n,
            "dtype": "float",
            "timings": {"patch": {"speedup_vs_B1": speed}},
        }
        for n, speeds in ((8, [0.8, 0.9]), (64, [1.05, 0.99]), (128, [1.1, 1.2]))
        for speed in speeds
    ]
    assert list(crossing_pairs(rows, "x", "float", "patch")) == [(8, 128)]

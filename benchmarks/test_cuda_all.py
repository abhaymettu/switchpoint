"""Offline CPU fixtures. No downloads, GPU calls or pretrained examples."""

import pytest
import torch
from torch import nn

import switchpoint
import workloads
from workloads.pretrained_unselected import Batch, Workload, POLICIES
from . import cuda_all, cold_pretrained as arm, run_pretrained_unselected as replay


class FakeTimer:
    @staticmethod
    def measure(call):
        a, b = call(0), call(99)
        assert a.shape == b.shape if torch.is_tensor(a) else a[0].shape == b[0].shape
        return {"p50_ms": 1.0, "peak_mib": 1.0}


@torch.inference_mode()
@pytest.mark.parametrize("name", ["retrieval", "sequence"])
def test_whole_row(name):
    data = {}
    for split in ("discovery", "controls"):
        c = workloads.load(name, split)
        data[name, split] = {
            "state": c.model.state_dict(),
            "inputs": c.example_inputs,
            "context": c.context,
            "ids": c.ids,
            "unit": c.unit,
        }
    result = cuda_all.whole_row(name, data, "cpu", FakeTimer.measure)
    for split in ("discovery", "controls"):
        block = result[split]
        assert set(block["timings"]) == {
            "B0",
            "B1",
            "R1",
            "R2",
            "SP-gated",
            "SP-static",
        }
        assert block["results"]["SP-gated"]["flips"] == 0
        assert block["results"]["SP-gated"]["triggers"] is not None


@torch.inference_mode()
@pytest.mark.parametrize("name", ["G1", "G2"])
def test_stress(name):
    result = cuda_all.stress(name, "cpu", FakeTimer.measure, small=True)
    assert set(result["timings"]) == {
        "B0",
        "B1",
        "R1",
        "R2",
        "SP-gated",
        "SP-static",
        "manual-sparse",
    }
    assert result["auto"]["forwards"] > 0
    assert result["results"]["SP-static"]["work"]["flops"] > 0


@pytest.mark.parametrize("name", ["vision", "sentiment", "autocomplete"])
def test_native_runner(name, monkeypatch, tmp_path):
    sequence = name == "autocomplete"

    class Fixture(nn.Module):
        def __init__(self):
            super().__init__()
            self.head = nn.Linear(2, 2, bias=False)
            self.head.weight.data.copy_(torch.eye(2))
            self.act = nn.ReLU(inplace=name == "vision")

        def forward(self, x):
            y = self.act(x.clone())
            return self.head(y[:, None])[:, 0] if sequence else self.head(y)

    x = torch.tensor([[1.0, 1.001], [2.0, 1.0]])
    batches = [
        Batch(s, i, [i, i + 1], [1, 0], (x,), [str(i), str(i + 1)])
        for i, s in zip(range(0, 8, 2), replay.SPLITS)
    ]
    monkeypatch.setattr(
        replay, "load", lambda *_: Workload(Fixture().eval(), "head", batches)
    )
    data = replay.evaluate(
        name, None, tmp_path, switchpoint, "cpu", FakeTimer, arm.discover
    )
    assert data["solver_supported"] and not data["errors"]
    assert set(data["heldout"]) == {*POLICIES, "SP_fast", "SP"}
    assert data["heldout"]["SP"]["flips"] == 0
    assert data["heldout"]["SP_fast"]["flips"] == data["heldout"]["B0"]["flips"] == 2

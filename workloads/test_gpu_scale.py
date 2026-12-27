"""Regression tests on public draws only, never sealed evaluation inputs."""

import pytest
import torch

from benchmarks import cuda_scale as runner
from workloads.gpu_scale import build


@pytest.fixture(scope="module", autouse=True)
def threads():
    before = torch.get_num_threads()
    torch.set_num_threads(min(3, before))
    yield
    torch.set_num_threads(before)


@pytest.mark.parametrize("name,n", [("G1", 96), ("G2", 16)])
@torch.inference_mode()
def test_full_width_independent_targets_and_repairs(name, n):
    model = build(name)
    xs, target, latent = model.sample(n, seed=13, hard=1)
    reference = runner.predict(model, xs, "B1")
    mixed = runner.predict(model, xs, "B0")
    head = runner.predict(model, xs, "R1")
    assert torch.equal(reference.decision, target)
    assert torch.equal(model(*xs), reference.logits)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        assert torch.equal(model(*xs), mixed.logits)
    wrong = mixed.decision != target
    assert 0 < wrong.sum() < n
    if name == "G1":
        assert torch.equal(wrong, mixed.internal.argmax(-1) != latent)
        assert runner.margin(mixed.logits)[wrong].min() > 10
    assert (head.decision[wrong] == target[wrong]).float().mean() < 0.20
    config = runner.calibrate(name, reference, mixed, head)
    r2 = runner.predict(model, xs, "R2", config["thresholds"]["R2"])
    assert torch.equal(
        r2.decision, torch.where(r2.triggered, head.decision, mixed.decision)
    )
    repair, footprint = runner.measured_forward(model, xs, "SP-static")
    assert torch.equal(repair.decision, target)
    assert torch.equal(repair.internal.argmax(-1), latent)
    assert 0 < footprint["promoted_flop_pct"] < (2 if name == "G1" else 15)
    assert footprint["fp32_flops"] == sum(
        footprint["stage_flops"][s] for s in runner.STAGES[name]
    )
    assert {g["dtype"] for g in footprint["gemms"]} == {
        "torch.float32",
        "torch.bfloat16",
    }
    assert torch.equal(runner.predict(model, xs, "SP-static").decision, repair.decision)
    gated = runner.predict(model, xs, "SP-gated", config["thresholds"]["SP-gated"])
    assert torch.equal(gated.decision, target)


@pytest.mark.parametrize("name", ["G1", "G2"])
@torch.inference_mode()
def test_gates_zero_partial_and_full_replay(name):
    model = build(name, 256, 1024)
    xs, *_ = model.sample(12, seed=611, hard=0.5)
    original = runner.predict(model, xs, "B0")
    assert all(
        torch.equal(a, b)
        for a, b in zip(xs, model.sample(12, 611, hard=0.5)[0], strict=True)
    )
    for gate, static in [("R2", "R1"), ("SP-gated", "SP-static")]:
        precise = runner.predict(model, xs, static)
        replay, c = runner.measured_forward(model, xs, gate, 0.0)
        assert not replay.triggered.any() and c["fp32_flops"] == 0
        for k in (0, 5, 12):
            mask = torch.arange(12) < k
            replay = runner.predict(model, xs, gate, 0.0, mask)
            assert torch.equal(replay.triggered, mask)
            assert torch.equal(
                replay.decision, torch.where(mask, precise.decision, original.decision)
            )


def test_exact_threshold_ties_and_no_new_control_errors():
    def prediction(choices, gaps):
        return runner.Prediction(
            torch.tensor(choices),
            torch.tensor([[g, 0.0] for g in gaps]),
            torch.zeros(4, 2),
            None,
        )

    ref = prediction([1, 1, 1, 1], [1] * 4)
    base = prediction([0, 0, 0, 1], [0.0, 1.0, 1.0, 1.0])
    head = prediction([1, 1, 1, 0], [1] * 4)
    config = runner.calibrate("G1", ref, base, head)
    assert config["R2_masks"] == 3
    assert config["R2_fit"] == {"triggers": 1, "fixes": 1, "regressions": 0}
    assert config["R2_best_possible_fixes"] == 3


def test_forced_mix_and_idle_experts():
    masks = dict(runner.forced_masks(7, "cpu"))
    for pct in (0, 1, 5, 10, 25, 100):
        assert int(torch.stack(masks[f"forced_{pct}"]).sum()) == pct * 7
    m = build("G1", 128, 512)
    x = torch.ones(3, 128)
    assert torch.equal(
        m.experts(x, torch.zeros(3, dtype=torch.long)), m.experts.bank[0](x)
    )
    with pytest.raises(ValueError):
        runner.predict(m, (x,), "SP-gated")


def test_cuda_adapter_forwards_and_forced_schedules(monkeypatch):
    model = build("G1", 128, 512)
    inputs, *_ = model.sample(8, 29, hard=1)
    calls = []

    def measure(fn):
        calls.append(fn(0))
        return {"p50_ms": 1, "peak_mib": 1}

    monkeypatch.setattr(runner.h, "measure", measure)
    rows = [
        {"method": method, "slices": {"dev": {"n": 8, "triggers": 0}}}
        for method in runner.methods("G1")
    ]
    cfg = {"thresholds": {"SP-gated": 0.0, "R2": 0.0}}
    runner.time_cases(model, inputs, rows, cfg, True)
    assert len(calls) == 20
    for i, row in enumerate(rows):
        assert len(row["timings"]) == (7 if i >= 6 else 1)
        assert row["timings"]["empirical"]["speedup_vs_B1"] == 1
    with pytest.raises(TimeoutError):
        runner.time_cases(model, inputs, rows, cfg, True, deadline=0)

"""Small, local checks. No model weights, hub access or CUDA allocation."""

import hashlib
import random
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from benchmarks._checksum import file_sha256
from benchmarks.run_pretrained_unselected import (
    current_engine,
    decision,
    discover,
    footprint,
    scores,
    snapshot,
    wilson,
)
from workloads import pretrained_unselected as pack


def test_manifest_is_locked_and_disjoint():
    prereg = Path(pack.__file__).with_suffix(".md")
    assert hashlib.sha256(prereg.read_bytes()).hexdigest() == pack.LOCK
    assert prereg.with_name("requirements.txt").is_file()
    assert pack.WIDTH == {"vision": 256, "sentiment": 128, "autocomplete": 64}
    expected = list(range(3925))
    random.Random(2718).shuffle(expected)
    for name, width in pack.WIDTH.items():
        order = pack.index_rows(name)
        assert len(set(order)) == 4 * width
        assert order == (
            expected[:1024] if name == "vision" else list(range(4 * width))
        )
        assert all(len(digest) == 64 for _, _, digest in pack.files(name))


@pytest.mark.parametrize(
    "data",
    [b"", b"abc", bytes(range(256)) * 4097],
    ids=["empty", "short", "multi-chunk"],
)
def test_streaming_checksum(tmp_path, data):
    path = tmp_path / "sample"
    path.write_bytes(data)
    assert file_sha256(path) == hashlib.sha256(data).hexdigest()


def test_current_engine_uses_checkout_without_claiming_a_frozen_commit():
    engine = current_engine()
    src = Path(__file__).resolve().parents[1] / "src"
    assert Path(engine.__file__) == src / "switchpoint" / "__init__.py"
    assert engine.source_commit is None
    assert len(engine.source_hash) == 64
    with pytest.raises(ValueError, match="Expected frozen"):
        snapshot(src)


def test_wrong_source_or_cache_fails_offline(tmp_path):
    with pytest.raises(ValueError, match="Expected frozen"):
        snapshot(tmp_path)
    bad = tmp_path / "vision"
    bad.mkdir()
    (bad / "data").write_bytes(b"truncated")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        pack.prepare(tmp_path, tmp_path / "files.jsonl", offline=True)


def test_withheld_span_is_absent_and_positions_ignore_padding():
    class Encoder:
        eos_token_id = 999

        @staticmethod
        def encode(s, add_special_tokens):
            assert not add_special_tokens
            if s.startswith(" "):
                return [105, 106]
            return list(range(1, len(s) + 1))

    (ids, mask, pos), labels = pack.prompts(["ab word", "x" * 40 + " test"], Encoder())
    assert labels == [105, 105]
    assert ids[0, -3:].tolist() == [999, 1, 2]
    assert mask.sum(-1).tolist() == [2, 32]
    assert pos[0, -3:].tolist() == [0, 0, 1]
    assert ids[1].tolist() == list(range(9, 41))
    assert pos[1].tolist() == list(range(32))


class Tiny(nn.Module):
    def __init__(self, sequence, upstream):
        super().__init__()
        self.hidden = nn.Linear(2, 2, bias=False)
        self.head = nn.Linear(2, 2, bias=False)
        self.sequence = sequence
        delta = torch.tensor([[1.0, 0.0], [1.003, 0.5]])
        with torch.no_grad():
            self.hidden.weight.copy_(delta if upstream else torch.eye(2))
            self.head.weight.copy_(torch.eye(2) if upstream else delta)

    def forward(self, x):
        h = self.hidden(x)
        if self.sequence:
            return self.head(h[:, None, :])[:, 0, :]
        return self.head(h)


@pytest.mark.parametrize("sequence", [False, True])
@pytest.mark.parametrize("upstream", [False, True])
@torch.no_grad()
def test_replay_uses_fp32_weights_and_cached_activations(sequence, upstream):
    model = Tiny(sequence, upstream).eval()
    original = model.head
    work = pack.Workload(model, "head", [])
    x = torch.tensor([[1.0, 0.0], [1.0, 1.0]])
    for name in ("B1", "B0", "R1", "R2", "R3"):
        with pack.Ordinary(work, name) as f:
            pred, replay = f(x)
        assert model.head is original
        assert not original._forward_pre_hooks
        if name in ("R2", "R3"):
            assert replay.tolist() == [0]
        else:
            assert replay is None
        wins = name in ("B1", "R3") or (name in ("R1", "R2") and not upstream)
        assert decision(pred).tolist() == [int(wins), 1]
        assert pred.dtype == (torch.bfloat16 if name == "B0" else torch.float32)


def test_failed_policy_cleans_up_hooks_and_module_identity():
    model = Tiny(False, False)
    original = model.head
    for name in ("R1", "R2"):
        with (
            pytest.raises(RuntimeError, match="abort"),
            pack.Ordinary(pack.Workload(model, "head", []), name),
        ):
            raise RuntimeError("abort")
        assert model.head is original
        assert not model.head._forward_pre_hooks


def test_calibration_sees_only_first_discovery_requests_even_on_refusal():
    seen = []

    class Refuse:
        @staticmethod
        def Problem(model, a, decider, *, examples, **kwargs):
            seen.extend([a[0][0].item(), examples[0][0][0].item()])
            raise ValueError("no graph")

    batches = [
        SimpleNamespace(split="S" + str(1 + i // 2), inputs=(torch.tensor([i]),))
        for i in range(8)
    ]
    report, plans = discover(pack.Workload(nn.Identity(), "", batches), Refuse, "cpu")
    assert seen == [0, 2]
    assert not plans
    assert "no graph" in report["solver_failure"]


def test_harm_is_not_disagreement_and_missing_is_not_a_win():
    rows = [
        {"label": 1, "B1": 1, "B0": 0, "R": 1},  # correct repair
        {"label": 0, "B1": 1, "B0": 0, "R": 1},  # lost B0 improvement
        {"label": 1, "B1": 1, "B0": 1, "R": 0},  # new harm
        {"label": 2, "B1": 1, "B0": 1, "R": 0},  # wrong-to-wrong
        {"label": 1, "B1": 0, "B0": 1, "R": 1},  # preserved gain
        {"label": 1, "B1": 0, "B0": 0},  # missing
    ]
    s = scores(rows, "R")
    assert (s["paired"], s["expected"]) == (5, 6)
    assert s["flips"] == 3
    assert s["harm"] == s["gains"] == s["neutral"] == 1
    assert s["net_misses"] == 0
    assert s["lost_correct_B0"] == s["regressions"] == s["repaired"] == 2
    assert scores(rows, "unavailable") == {"expected": 6, "paired": 0}
    assert 0 < wilson(0, 256)[1] < 0.02


def test_promotion_and_replay_have_different_denominators():
    counts = {"counted_per_request": 1600, "head_per_row": 10}
    assert footprint("R1", 32, 0, 16, counts)["promoted_pct"] == 10
    assert footprint("R2", 32, 4, 16, counts)["counted_flops"] == 3240
    assert footprint("R3", 32, 4, 16, counts)["extra_pct"] == 12.5
    assert footprint("R3", 32, 4, 16, counts)["promoted_pct"] == pytest.approx(100 / 9)
    assert footprint("explicit", 32, 0, 16, counts) is None


def test_cuda_measure_interface_cycles_only_the_heldout_requests():
    from benchmarks.run_pretrained_unselected import execute

    batches = [
        pack.Batch(
            f"S{i + 1}", i, [i], [0], (torch.tensor([[float(i), 0.0]]),), ["fixture"]
        )
        for i in range(4)
    ]
    calls = []

    class Measure:
        @staticmethod
        def measure(fn):
            calls.extend(fn(i)[1][0, 0].item() for i in range(5))
            return {"iterations": len(calls)}

    stats = {}
    rows = [{} for _ in batches]
    execute(
        pack.Workload(nn.Identity(), "", batches),
        "B1",
        lambda scores: (scores, None),
        "cpu",
        Measure,
        rows,
        stats,
    )
    assert calls == [2, 3, 2, 3, 2]
    assert [row["B1"] for row in rows] == [0, 0, 0, 0]
    assert stats["cuda"]["iterations"] == 5

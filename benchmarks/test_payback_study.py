"""Portable checks of discovery cost and the decision to search."""

import pytest

from benchmarks.payback_study import STOCK, crossing, gates, outcome, vision_indices


@pytest.mark.parametrize(
    "seconds, stock, repair, batches",
    [
        (0.250203609, 35.591191, 10.156794, 10),
        (0.439979024, 26.9745255, 16.918051, 44),
        (0.439979024, 26.7436845, 16.909174, 45),
        (0.001, 1.1, 1, 10),
        (0.1, 1, 1, "infinity"),
        (0.1, 1, 2, "infinity"),
        (0.1, 1, None, "missing"),
        (None, 2, 1, "untimed"),
    ],
)
def test_crossing(seconds, stock, repair, batches):
    assert crossing(seconds, stock, repair) == batches


def test_vision_split():
    splits = vision_indices()
    assert [len(rows) for rows in splits.values()] == [960] * 4
    assert len(set().union(*splits.values())) == 3840


def test_beneficial_flips_and_exact_alternative_stop_discovery():
    rows = [dict(label=2, B1=1, B0=2), dict(label=1, B1=1, B0=1)]
    scores = outcome(rows, "B0")
    assert (scores["flips"], scores["gains"], scores["harm"]) == (1, 1, 0)
    dev = {
        "timing": {m: {"ms": 2 if m in STOCK[:2] else 1} for m in STOCK},
        "scores": {m: dict(scores) for m in STOCK},
    }
    dev["scores"]["B1-tf32"]["flips"] = 0
    result = gates(dev)
    assert result["A"] == ["B0", "F16"]
    assert result["B"] == {"flips": [], "harm": []}
    assert result["candidate"] is None

    # Lose the exact alternative, then test the strict speed threshold.
    dev["scores"]["B1-tf32"]["flips"] = 1
    assert gates(dev)["candidate"] == "B0"
    dev["timing"]["B1-tf32"]["ms"] = 1.15
    assert gates(dev)["A"] == []
    assert gates(dev)["candidate"] is None

import json
import subprocess
import sys

import pytest
import torch
from cases import Endpoint, Routed, pick

import switchpoint as sp


@pytest.mark.parametrize("compact", [True, False])
def test_standalone(tmp_path, compact):
    x = torch.tensor([[1.001]])
    p = sp.Problem(Routed(), (x, torch.ones(1, 16)), pick)
    plan = p.solve()
    script = plan.emit_reproducer(tmp_path / "reproduce.py", compact=compact)
    source = script.read_text()
    assert "import switchpoint" not in source
    assert "torch.ops.aten" in source and "weights_only=True" in source
    if compact:
        assert "aten.addmm" not in source  # feature body was cut
        assert "frontier = ('x', 'add', 'neg')" in source
    run = subprocess.run(
        [sys.executable, "-I", str(script)], capture_output=True, text=True, check=True
    )
    assert "verified observed flip and recovery" in run.stdout
    assert "reference / fast / repaired [[1], [0], [1]]" in run.stdout
    assert "sub |" in run.stdout


def test_endpoint_export_override_and_validation(tmp_path):
    x = torch.tensor([[1.0, 0.0]])
    p = sp.Problem(Endpoint(), x, pick, controls=[torch.ones(1, 2)])
    path = tmp_path / "case.py"
    with pytest.raises(ValueError, match="flip"):
        p.solve().emit_reproducer(path, index=1)
    with pytest.raises(TypeError, match="static"):
        p.solve("selective_output_recompute").emit_reproducer(path)
    text = (
        p.solve()
        .emit_reproducer(path, decision_source="decide = lambda x:x.argmax(-1)")
        .read_text()
    )
    assert "decide = lambda" in text


def test_cost_fields_are_serializable_and_cover_replay():
    x = torch.tensor([[1.0, 0.0]])
    p = sp.Problem(Endpoint(), x, pick, controls=[torch.ones(1, 2)])
    r = sp.benchmark(p.solve("selective_output_recompute"), repeats=3)
    json.dumps([r, p.evidence()])
    assert r["known_flops"] == 16 and r["promoted_fraction"] == 0.25
    assert r["extra_replay_fraction"] == 0.25
    assert r["peak_incremental_bytes"] > 0 and r["resident_weight_bytes"] > 0
    assert r["median_us"] > 0 and len(r["samples_us"]) == 3
    assert r["discovery"]["validation_replays"] == 1


def test_quickstart_refuses_to_overwrite_existing_repro(tmp_path):
    from pathlib import Path

    script = Path(__file__).resolve().parents[1] / "examples" / "quickstart.py"
    sentinel = tmp_path / "repro.py"
    sentinel.write_text("# sentinel\n")
    run = subprocess.run(
        [sys.executable, str(script)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert run.returncode != 0
    assert "already exists" in run.stderr
    assert sentinel.read_text() == "# sentinel\n"

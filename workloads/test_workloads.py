"""CPU acceptance tests. Frozen development rows target the documented backend."""

import pytest
import torch

from . import NAMES, SPLITS, load
from .baselines import MODES, changed, predict, promote
from .sequence import vocabulary


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize("name", NAMES)
def test_decisions_and_partition(name):
    seen = set()
    for split in SPLITS:
        case = load(name, split)
        assert case.fn is case.model
        assert not case.model.training
        ids = set(case.ids.tolist())
        assert not seen.intersection(ids)
        seen.update(ids)
        assert len(ids) == len(case.ids)
        p, b, h = (predict(case, mode) for mode in MODES)
        assert p.shape == b.shape == h.shape
        assert p.dtype == b.dtype == h.dtype == torch.long
        low, head = changed(p, b), changed(p, h)
        reference = case.costs(p, case.context)
        for prediction in (p, b, h):
            cost = case.costs(prediction, case.context)
            assert cost.shape == case.ids.shape
            assert torch.isfinite(cost).all()
            assert case.consequence_fn(prediction, case.context) == cost.mean()
        harm = case.costs(b, case.context) - reference
        residual = case.costs(h, case.context) - reference
        if name == "radio":
            assert torch.equal(h, p)
            assert reference.sum() == 0
        if name == "braking":
            speed, limit = case.context
            exact = (2 * speed.double() - limit.double()).ceil().long()
            assert torch.equal(p, exact)
            assert reference.sum() == 0
        if split == "discovery":
            minimum = {"sequence": 2, "braking": 0.5}.get(name, 1)
            assert len(ids) == 8 and low.all() and (harm >= minimum).all()
            if name != "radio":
                assert head.all() and (residual > 0).all()
        elif split == "controls":
            assert len(ids) == 64 and not low.any() and not head.any()
        else:
            assert ids == set(range(4096, 8192))
            assert low.any() and not low.all() and (harm > 0).any()
            if name != "radio":
                assert (low & head & (residual > 0)).any()


def test_greedy_decoder_calls_fp32_head_before_each_choice():
    case = load("sequence")
    model = promote(case.model, "head")
    dtypes = []
    model.head.register_forward_hook(
        lambda _, args, output: dtypes.append(output.dtype)
    )
    with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16):
        out = model(*case.example_inputs)
    assert dtypes == [torch.float32] * 8
    assert torch.equal(case.decision_fn(out), predict(case, "head_fp32"))
    assert torch.unique(vocabulary(), dim=0).size(0) == 4**8


def test_reranking_cannot_recover_an_absent_id():
    case = load("retrieval")
    with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16):
        _, candidates = case.model(*case.example_inputs)
    assert not (candidates == case.ids[:, None]).any()
    assert torch.equal(predict(case, "fp32"), case.ids)


def test_unknown_split_is_rejected():
    with pytest.raises(ValueError):
        load("sequence", "other")

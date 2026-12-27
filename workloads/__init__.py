"""Deterministic, self-contained PyTorch decision workloads."""

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from . import braking, radio, retrieval

NAMES = ("radio", "retrieval", "sequence", "braking")
SPLITS = ("discovery", "controls", "heldout_unseen")
POOL_SIZE = 4096
INDICES = Path(__file__).with_name("splits.json")


def _symbols(logits):
    return logits.argmax(-1)


def _errors(decision, context):
    return decision.ne(context[0]).sum(-1).double()


def _miss(decision, context):
    return decision.ne(context[0]).double()


@dataclass
class Case:
    name: str
    model: nn.Module
    example_inputs: tuple[torch.Tensor, ...]
    context: tuple[torch.Tensor, ...]
    ids: torch.Tensor
    decision_fn: Callable
    costs: Callable
    unit: str

    @property
    def fn(self):
        return self.model

    def consequence_fn(self, decision, context):
        """Mean downstream cost per input. Use costs for individual rows."""
        return self.costs(decision, context).mean()

    def subset(self, rows):
        def select(tensors):
            return tuple(t[rows] for t in tensors)

        return Case(
            self.name,
            self.model,
            select(self.example_inputs),
            select(self.context),
            self.ids[rows],
            self.decision_fn,
            self.costs,
            self.unit,
        )


def _pool(name, *, heldout):
    from . import sequence

    offset = POOL_SIZE if heldout else 0
    ids = torch.arange(offset, offset + POOL_SIZE)
    seed = 947 if heldout else 111
    with torch.random.fork_rng(devices=[]), torch.autocast("cpu", enabled=False):
        if name == "radio":
            model, chips, bits = radio.receiver(POOL_SIZE, seed)
            fields = (
                model,
                (chips,),
                (bits,),
                ids,
                radio.decode,
                _errors,
                "bit errors",
            )
        elif name == "retrieval":
            model, gallery = retrieval.build_index()
            features = retrieval.queries(gallery, ids, seed)
            fields = (
                model,
                (features,),
                (ids,),
                ids,
                retrieval.nearest,
                _miss,
                "misses",
            )
        elif name == "sequence":
            x = sequence.vocabulary()[ids]
            fields = (
                sequence.pretrained(),
                (x,),
                (x.flip(1),),
                ids,
                _symbols,
                _errors,
                "symbol errors",
            )
        elif name == "braking":
            states = braking.scenarios(POOL_SIZE, seed)
            fields = (
                braking.BrakePlanner(),
                states,
                states,
                ids,
                braking.braking_action,
                braking.overrun,
                "metres past limit",
            )
        else:
            raise ValueError(f"expected one of {NAMES}, got {name!r}")
    case = Case(name, *fields)
    case.model.eval().requires_grad_(False)
    return case


def load(name, split="discovery"):
    """Return only the requested rows. No inference or label filtering at load time."""
    if split not in SPLITS:
        raise ValueError(f"expected one of {SPLITS}, got {split!r}")
    heldout = split == "heldout_unseen"
    case = _pool(name, heldout=heldout)
    if heldout:
        return case
    rows = json.loads(INDICES.read_text())[name][split]
    return case.subset(rows)

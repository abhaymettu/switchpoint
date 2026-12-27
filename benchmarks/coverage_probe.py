"""Compare discovery surfaces on generated data only. Run as a module."""

import copy
import json
from itertools import combinations

import torch
from torch.overrides import TorchFunctionMode

from switchpoint import AutocastGraph, Problem, UnsupportedGraph
from switchpoint.autocast import _KERNELS, _Promote
from switchpoint.graph import same

from .coverage_models import controls, decide, inputs, model_for


class Calls(TorchFunctionMode):
    def __init__(self):
        super().__init__()
        self.names = []

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func.__name__ in _KERNELS:
            self.names.append(func.__name__)
        return func(*args, **(kwargs or {}))


def _leaf_trials(model, batches):
    """Try every joint mask of linear/conv leaves, including shared aliases."""
    names = [
        key
        for key, layer in model.named_modules()
        if isinstance(layer, (torch.nn.Linear, torch.nn.Conv2d))
    ]
    refs = [decide(model(*args, **kw)) for args, kw in batches]
    trials = []
    for count in range(len(names) + 1):
        for mask in combinations(names, count):
            candidate = copy.deepcopy(model)
            for key in mask:
                layer = candidate.get_submodule(key)
                layer.forward = _Promote(layer.forward).forward
            with torch.autocast("cpu", dtype=torch.bfloat16):
                wrong = [
                    int((decide(candidate(*args, **kw)) != ref).sum())
                    for (args, kw), ref in zip(batches, refs)
                ]
            trials.append({"mask": mask, "discovery": wrong[0], "controls": wrong[1]})
    return trials


@torch.no_grad()
def probe(name):
    model = model_for(name)
    args, kw = inputs(name, 100, 512)
    _, clean = controls(name, model)
    record = {"leaf_trials": _leaf_trials(model, [(args, kw), clean])}
    try:
        traced = AutocastGraph(model).compile()
    except UnsupportedGraph as err:
        record["native_fx"] = str(err)
        traced = None
    if not kw:
        try:
            Problem(model, args, decide)
            record["explicit"] = "accepted"
        except UnsupportedGraph as err:
            record["explicit"] = str(err)
    oracle = decide(model(*args, **kw))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        output = model(*args, **kw)
        low = decide(output)
        record["flips"] = int((low != oracle).sum())
        if traced:
            record["native_fx"] = same(output, traced(*args, **kw))
        with Calls() as seen:
            observed = model(*args, **kw)
        record["python_calls"] = seen.names
        record["python_equal"] = (
            same(vars(output), vars(observed)) if kw else same(output, observed)
        )
        layers = []
        hooks = [
            m.register_forward_hook(lambda *_, key=k: layers.append(key))
            for k, m in model.named_modules()
            if not list(m.children())
        ]
        try:
            hooked = model(*args, **kw)
        finally:
            for hook in hooks:
                hook.remove()
        record["leaves"] = layers
        record["hooks_equal"] = (
            same(vars(output), vars(hooked)) if kw else same(output, hooked)
        )
    return record


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(
        json.dumps({name: probe(name) for name in ("cnn", "encoder", "lm")}, indent=2)
    )

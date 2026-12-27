"""FP32 reference, CPU BF16 autocast, and last-layer recomputation."""

from copy import deepcopy

import torch
from torch import nn

MODES = ("fp32", "bf16", "head_fp32")


class FullPrecision(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.layer = layer

    def forward(self, *args):
        with torch.autocast(args[0].device.type, enabled=False):
            return self.layer(
                *(x.float() if x.is_floating_point() else x for x in args)
            )


def promote(model, *layers):
    model = deepcopy(model)
    for name in layers:
        setattr(model, name, FullPrecision(getattr(model, name)))
    return model


@torch.inference_mode()
def predict(case, mode):
    if mode not in MODES:
        raise ValueError(mode)
    model = promote(case.model, "head") if mode == "head_fp32" else case.model
    with torch.autocast(
        case.ids.device.type, dtype=torch.bfloat16, enabled=mode != "fp32"
    ):
        return case.decision_fn(model(*case.example_inputs))


def changed(reference, other):
    return (reference != other).reshape(len(reference), -1).any(1)

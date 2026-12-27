"""Regenerate development row IDs without consulting held-out data or any repair."""

import argparse
import json
from pathlib import Path

import torch

from . import NAMES, _pool
from .baselines import changed, predict


def freeze():
    result = {}
    for name in NAMES:
        pool = _pool(name, heldout=False)
        ref = predict(pool, "fp32")
        mixed = predict(pool, "bf16")
        flips = changed(ref, mixed)
        threshold = {"sequence": 2, "braking": 0.5}.get(name, 1)
        harmful = (pool.costs(ref, pool.context) == 0) & (
            pool.costs(mixed, pool.context) >= threshold
        )
        failures = pool.ids[flips & harmful][:8]
        controls = pool.ids[~flips][:64]
        if len(failures) != 8 or len(controls) != 64:
            raise RuntimeError(f"insufficient candidates on this backend for {name}")
        result[name] = {"discovery": failures.tolist(), "controls": controls.tolist()}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.destination.write_text(json.dumps(freeze(), indent=2) + "\n")

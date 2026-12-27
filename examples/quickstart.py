"""A single rounding tie and a control that must keep its winner."""

from pathlib import Path

import torch
from switchpoint import autocast_problem


def decide(scores):
    return scores.argmax(-1)


if __name__ == "__main__":
    repro_path = Path("repro.py")
    if repro_path.exists():
        raise SystemExit(
            f"{repro_path} already exists; remove or move it before running quickstart.py."
        )
    model = torch.nn.Linear(2, 2, bias=False).eval()
    with torch.no_grad():
        model.weight.copy_(torch.eye(2))
    x = torch.tensor([[1.0, 1.001], [2.0, 1.0]])
    problem = autocast_problem(model, x, decide)
    plan = problem.solve()
    with torch.no_grad():
        print("FP32", decide(model(x)).tolist())
        with problem.amp():
            print("BF16", decide(model(x)).tolist())
            print("Fixed", decide(plan(x)).tolist())
    print("Promoted", plan.promoted)
    plan.export_reproducer(repro_path)

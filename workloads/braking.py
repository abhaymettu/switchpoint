"""Enumerate constant-deceleration trajectories up to a merge deadline."""

import torch
from torch import nn


class BrakePlanner(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("actions", torch.arange(17).float() / 2)
        self.transition = nn.Linear(3, 3, bias=False)
        self.head = nn.Linear(3, 1, bias=False)
        dt = 0.1
        dynamics = torch.tensor(
            [
                [1.0, dt, -0.5 * dt**2],
                [0.0, 1.0, -dt],
                [0.0, 0.0, 1.0],
            ]
        )
        self.transition.weight = nn.Parameter(dynamics, requires_grad=False)
        self.head.weight = nn.Parameter(dynamics[:1].clone(), requires_grad=False)

    def forward(self, speed, limit):
        speed, decel = torch.broadcast_tensors(speed[:, None], self.actions)
        state = torch.stack([torch.zeros_like(speed), speed, decel], dim=-1)
        for _ in range(19):
            state = self.transition(state)
        distance = self.head(state).squeeze(-1)
        return limit[:, None] - distance


def braking_action(slack):
    # Smallest feasible deceleration, or maximum braking if none is feasible.
    safe = (slack >= 0).long()
    return torch.where(safe.any(1), safe.argmax(1), safe.shape[1] - 1)


def overrun(action, context):
    speed, limit = context
    # Closed form in double precision. Speed stays positive throughout.
    distance = 2 * speed.double() - action.double()
    return (distance - limit.double()).clamp_min(0)


def scenarios(n, seed):
    rng = torch.Generator().manual_seed(seed)
    speed = 20 + 12 * torch.rand(n, generator=rng)
    limit = 2 * speed - 14 * torch.rand(n, generator=rng)
    return speed, limit

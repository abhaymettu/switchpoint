"""Observed decision repair for deterministic PyTorch inference."""

from .autocast import AutocastGraph, AutocastProblem
from .coverage import Call, EagerProblem, autocast_problem
from .benchmark import benchmark, break_even, evaluate_gate
from .diagnostics import margin
from .graph import UnsupportedGraph
from .repro import export_reproducer
from .runtime import Gate
from .solver import METHODS, Plan, Problem, solve

__all__ = [
    "METHODS",
    "AutocastGraph",
    "AutocastProblem",
    "Call",
    "EagerProblem",
    "autocast_problem",
    "Gate",
    "Plan",
    "Problem",
    "UnsupportedGraph",
    "benchmark",
    "break_even",
    "evaluate_gate",
    "export_reproducer",
    "margin",
    "solve",
]

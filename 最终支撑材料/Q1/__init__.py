"""Problem 1 solver based on node-centered FVM, Backward Euler, and Picard iteration."""

from .config import ModelParameters, SolverConfig
from .environment import EnvironmentData
from .grid import FVGrid, create_grid
from .solver import Problem1Result, sample_result_for_output, solve_problem1

__all__ = [
    "EnvironmentData",
    "FVGrid",
    "ModelParameters",
    "Problem1Result",
    "SolverConfig",
    "create_grid",
    "sample_result_for_output",
    "solve_problem1",
]


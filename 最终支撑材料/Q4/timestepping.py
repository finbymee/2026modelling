# -*- coding: utf-8 -*-
"""Q4 timestepping: variable-step BDF2 coefficients and nominal dt schedule.

Replicates the frozen Q3 convention exactly (Mode A equivalence):
  omega = dt_n / dt_{n-1}
  a0 = (1 + 2 omega)/(1 + omega), a1 = 1 + omega, a2 = -omega^2/(1 + omega)
First accepted step: Backward Euler (a0 = a1 = 1, a2 = 0).
dt schedule: 0.0625 s for t < 600 s, 5 s afterwards, with clamps to the
600-s transition and to the 60-s output grid (same as frozen Q3).
"""
import numpy as np


def bdf_coefficients(dt: float, dt_previous: float, first_step: bool, scheme: str = "bdf2"):
    if first_step or scheme.lower() == "be":
        return 1.0, 1.0, 0.0
    if dt <= 0 or dt_previous <= 0:
        raise ValueError("BDF2 time steps must be positive.")
    omega = dt / dt_previous
    a0 = (1.0 + 2.0 * omega) / (1.0 + omega)
    a1 = 1.0 + omega
    a2 = -(omega**2) / (1.0 + omega)
    return a0, a1, a2


def nominal_dt(t: float, config) -> float:
    """Nominal timestep at time t (frozen Q3 schedule, incl. output clamp)."""
    dt = config.early_dt if t < config.early_end else config.late_dt
    if t < config.early_end and t + dt > config.early_end:
        dt = config.early_end - t
    next_output = (
        np.floor(t / config.output_dt + 1.0e-12) * config.output_dt + config.output_dt
    )
    if t + dt > next_output + 1.0e-12:
        dt = next_output - t
    if dt <= 0:
        raise RuntimeError("Non-positive timestep selected.")
    return float(dt)

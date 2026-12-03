import numpy as np

from environment import EnvironmentData

from fvm import assemble_implicit_system, implicit_rhs
from grid import FVGrid
from material_properties import nodal_heat_capacity, thermal_conductivity
from config import ModelParameters


def solve_heat_step(
    temperature_old: np.ndarray,
    temperature_iterate: np.ndarray,
    moisture_iterate: np.ndarray,
    t_next: float,
    dt: float,
    environment: EnvironmentData,
    grid: FVGrid,
    parameters: ModelParameters,
) -> np.ndarray:
    capacity = nodal_heat_capacity(moisture_iterate)
    face_moisture = 0.5 * (moisture_iterate[:-1] + moisture_iterate[1:])
    face_conductivity = thermal_conductivity(face_moisture)

    system = assemble_implicit_system(
        grid=grid,
        dt=dt,
        capacity=capacity,
        face_diffusivity=face_conductivity,
        boundary_transfer_coefficient=parameters.heat_transfer_coefficient,
    )
    rhs = implicit_rhs(
        temperature_old,
        system.boundary_rhs_coefficient,
        float(environment.temperature_kelvin_at(t_next)),
    )
    updated = system.solve(rhs)

    if np.any(~np.isfinite(updated)):
        raise FloatingPointError("Heat solve produced NaN or Inf.")
    return updated

import numpy as np

from environment import EnvironmentData

from fvm import assemble_implicit_system, implicit_rhs
from grid import FVGrid
from material_properties import diffusivity
from config import ModelParameters


def solve_moisture_step(
    moisture_old: np.ndarray,
    temperature_iterate: np.ndarray,
    moisture_iterate: np.ndarray,
    t_next: float,
    dt: float,
    environment: EnvironmentData,
    grid: FVGrid,
    parameters: ModelParameters,
) -> np.ndarray:
    face_moisture = 0.5 * (moisture_iterate[:-1] + moisture_iterate[1:])
    face_temperature = 0.5 * (temperature_iterate[:-1] + temperature_iterate[1:])
    face_diffusivity = diffusivity(face_moisture, face_temperature)

    system = assemble_implicit_system(
        grid=grid,
        dt=dt,
        capacity=1.0,
        face_diffusivity=face_diffusivity,
        boundary_transfer_coefficient=parameters.mass_transfer_coefficient,
    )
    rhs = implicit_rhs(
        moisture_old,
        system.boundary_rhs_coefficient,
        float(environment.moisture_at(t_next)),
    )
    updated = system.solve(rhs)

    if np.any(~np.isfinite(updated)):
        raise FloatingPointError("Moisture solve produced NaN or Inf.")
    return updated

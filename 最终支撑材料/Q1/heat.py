import numpy as np
from scipy.sparse import linalg

from .config import ModelParameters, SolverConfig
from .environment import EnvironmentData
from .fvm import assemble_implicit_system, implicit_rhs
from .grid import FVGrid


def solve_temperature(
    params: ModelParameters,
    environment: EnvironmentData,
    grid: FVGrid,
    config: SolverConfig,
) -> tuple[np.ndarray, np.ndarray]:
    n_steps = int(round(params.final_time / config.dt))
    if not np.isclose(n_steps * config.dt, params.final_time, rtol=0.0, atol=1.0e-12):
        raise ValueError("final_time / dt must be an integer.")
    times = np.linspace(0.0, params.final_time, n_steps + 1)
    temperature = np.empty((n_steps + 1, grid.n_nodes), dtype=float)
    temperature[0, :] = params.initial_temperature

    system = assemble_implicit_system(
        grid=grid,
        dt=config.dt,
        capacity=params.thermal_capacity,
        face_diffusivity=np.full(grid.n_intervals, params.thermal_conductivity),
        boundary_transfer_coefficient=params.heat_transfer_coefficient,
    )
    solver = linalg.splu(system.matrix.tocsc())

    for n in range(n_steps):
        t_next = times[n + 1]
        rhs = implicit_rhs(
            temperature[n],
            system.boundary_rhs_coefficient,
            float(environment.temperature_at(t_next)),
        )
        temperature[n + 1] = solver.solve(rhs)

    if not np.all(np.isfinite(temperature)):
        raise FloatingPointError("Temperature solver produced non-finite values.")
    return times, temperature

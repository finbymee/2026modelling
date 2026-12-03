from dataclasses import dataclass, field

import numpy as np
from scipy.sparse import linalg

from .config import ModelParameters, SolverConfig
from .environment import EnvironmentData
from .fvm import assemble_implicit_system, implicit_rhs
from .grid import FVGrid


class PicardConvergenceError(RuntimeError):
    pass


@dataclass
class MoistureSolveInfo:
    iterations: list[int] = field(default_factory=list)
    halving_events: list[float] = field(default_factory=list)

    @property
    def max_iterations(self) -> int:
        return max(self.iterations, default=0)

    @property
    def total_iterations(self) -> int:
        return sum(self.iterations)


def _picard_step(
    moisture_old: np.ndarray,
    t_end: float,
    dt: float,
    params: ModelParameters,
    environment: EnvironmentData,
    grid: FVGrid,
    config: SolverConfig,
) -> tuple[np.ndarray, int]:
    iterate = np.array(moisture_old, dtype=float, copy=True)

    for iteration in range(1, config.picard_max_iterations + 1):
        face_moisture = 0.5 * (iterate[:-1] + iterate[1:])
        try:
            face_diffusivity = params.moisture_diffusivity(face_moisture)
        except ValueError as exc:
            raise PicardConvergenceError("Picard iterate produced non-positive moisture.") from exc

        system = assemble_implicit_system(
            grid=grid,
            dt=dt,
            capacity=1.0,
            face_diffusivity=face_diffusivity,
            boundary_transfer_coefficient=params.mass_transfer_coefficient,
        )
        rhs = implicit_rhs(
            moisture_old,
            system.boundary_rhs_coefficient,
            float(environment.moisture_at(t_end)),
        )
        updated = linalg.spsolve(system.matrix, rhs)
        change = float(np.max(np.abs(updated - iterate)))

        if not np.all(np.isfinite(updated)):
            raise PicardConvergenceError("Picard iteration produced non-finite values.")
        if change <= config.picard_tolerance:
            return updated, iteration
        iterate = updated

    raise PicardConvergenceError(
        f"Picard iteration did not converge within {config.picard_max_iterations} iterations."
    )


def _adaptive_picard_step(
    moisture_old: np.ndarray,
    t_start: float,
    dt: float,
    params: ModelParameters,
    environment: EnvironmentData,
    grid: FVGrid,
    config: SolverConfig,
    info: MoistureSolveInfo,
    subdivision: int = 0,
) -> tuple[np.ndarray, int]:
    try:
        return _picard_step(
            moisture_old=moisture_old,
            t_end=t_start + dt,
            dt=dt,
            params=params,
            environment=environment,
            grid=grid,
            config=config,
        )
    except PicardConvergenceError:
        if subdivision >= config.max_time_subdivisions:
            raise

        info.halving_events.append(float(t_start + dt))
        half_dt = 0.5 * dt
        moisture_mid, iterations_first = _adaptive_picard_step(
            moisture_old=moisture_old,
            t_start=t_start,
            dt=half_dt,
            params=params,
            environment=environment,
            grid=grid,
            config=config,
            info=info,
            subdivision=subdivision + 1,
        )
        moisture_new, iterations_second = _adaptive_picard_step(
            moisture_old=moisture_mid,
            t_start=t_start + half_dt,
            dt=half_dt,
            params=params,
            environment=environment,
            grid=grid,
            config=config,
            info=info,
            subdivision=subdivision + 1,
        )
        return moisture_new, iterations_first + iterations_second


def solve_moisture(
    params: ModelParameters,
    environment: EnvironmentData,
    grid: FVGrid,
    config: SolverConfig,
) -> tuple[np.ndarray, np.ndarray, MoistureSolveInfo]:
    n_steps = int(round(params.final_time / config.dt))
    if not np.isclose(n_steps * config.dt, params.final_time, rtol=0.0, atol=1.0e-12):
        raise ValueError("final_time / dt must be an integer.")

    times = np.linspace(0.0, params.final_time, n_steps + 1)
    moisture = np.empty((n_steps + 1, grid.n_nodes), dtype=float)
    moisture[0, :] = params.initial_moisture
    info = MoistureSolveInfo()

    for n in range(n_steps):
        moisture[n + 1], iterations = _adaptive_picard_step(
            moisture_old=moisture[n],
            t_start=times[n],
            dt=config.dt,
            params=params,
            environment=environment,
            grid=grid,
            config=config,
            info=info,
        )
        info.iterations.append(iterations)

    if not np.all(np.isfinite(moisture)):
        raise FloatingPointError("Moisture solver produced non-finite values.")
    return times, moisture, info

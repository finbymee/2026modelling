from dataclasses import dataclass, field
from time import perf_counter

import numpy as np

from config import ModelParameters, SolverConfig
from environment import EnvironmentData
from grid import FVGrid, create_grid
from heat_solver import solve_heat_step
from moisture_solver import solve_moisture_step


class PicardConvergenceError(RuntimeError):
    pass


@dataclass
class PicardInfo:
    nominal_iterations: list[int] = field(default_factory=list)
    accepted_substeps: list[int] = field(default_factory=list)
    iterations_per_accepted_substep: list[int] = field(default_factory=list)
    accepted_substep_end_times: list[float] = field(default_factory=list)
    halving_events: list[float] = field(default_factory=list)
    convergence_failures: int = 0
    max_subdivision_depth: int = 0

    @property
    def iterations(self) -> list[int]:
        return self.nominal_iterations

    @property
    def max_iterations(self) -> int:
        return max(self.iterations_per_accepted_substep, default=0)

    @property
    def failed_attempts(self) -> int:
        return self.convergence_failures



@dataclass(frozen=True)
class SolverResult:
    times: np.ndarray
    radii: np.ndarray
    temperature: np.ndarray
    moisture: np.ndarray
    parameters: ModelParameters
    config: SolverConfig
    picard_info: PicardInfo
    elapsed_seconds: float


def _validate_physical_state(
    temperature: np.ndarray,
    moisture: np.ndarray,
    check_finite: bool = False,
) -> None:
    if check_finite and (
        np.any(~np.isfinite(temperature)) or np.any(~np.isfinite(moisture))
    ):
        raise PicardConvergenceError("Physical state contains NaN or Inf.")
    if np.any(temperature <= 0.0):
        raise PicardConvergenceError("Temperature must remain positive in Kelvin.")
    if np.any(moisture <= 0.0):
        raise PicardConvergenceError("Moisture concentration must remain positive.")




def _picard_step(

    temperature_old: np.ndarray,
    moisture_old: np.ndarray,
    t_start: float,
    dt: float,
    environment: EnvironmentData,
    grid: FVGrid,
    parameters: ModelParameters,
    config: SolverConfig,
) -> tuple[np.ndarray, np.ndarray, int]:
    temperature_m = np.array(temperature_old, dtype=float, copy=True)
    moisture_m = np.array(moisture_old, dtype=float, copy=True)
    t_next = t_start + dt

    _validate_physical_state(temperature_m, moisture_m, check_finite=True)

    for iteration in range(1, config.picard_max_iterations + 1):
        try:
            temperature_new = solve_heat_step(


                temperature_old=temperature_old,
                temperature_iterate=temperature_m,
                moisture_iterate=moisture_m,
                t_next=t_next,
                dt=dt,
                environment=environment,
                grid=grid,
                parameters=parameters,
            )
            moisture_new = solve_moisture_step(
                moisture_old=moisture_old,
                temperature_iterate=temperature_m,
                moisture_iterate=moisture_m,
                t_next=t_next,
                dt=dt,
                environment=environment,
                grid=grid,
                parameters=parameters,
            )
        except (ValueError, FloatingPointError, RuntimeError) as exc:
            raise PicardConvergenceError("Invalid material property or linear solve failure.") from exc

        _validate_physical_state(temperature_new, moisture_new)
        temperature_error = float(np.max(np.abs(temperature_new - temperature_m)))

        moisture_error = float(np.max(np.abs(moisture_new - moisture_m)))
        if (
            temperature_error <= config.picard_tolerance_temperature
            and moisture_error <= config.picard_tolerance_moisture
        ):
            return temperature_new, moisture_new, iteration

        temperature_m = temperature_new
        moisture_m = moisture_new

    raise PicardConvergenceError(
        f"Picard iteration did not converge within {config.picard_max_iterations} iterations."
    )


def _adaptive_picard_step(
    temperature_old: np.ndarray,
    moisture_old: np.ndarray,
    t_start: float,
    dt: float,
    environment: EnvironmentData,
    grid: FVGrid,
    parameters: ModelParameters,
    config: SolverConfig,
    info: PicardInfo,
    subdivision: int = 0,
) -> tuple[np.ndarray, np.ndarray, list[tuple[float, int]]]:
    try:
        temperature_new, moisture_new, iterations = _picard_step(
            temperature_old,
            moisture_old,
            t_start,
            dt,
            environment,
            grid,
            parameters,
            config,
        )
        return temperature_new, moisture_new, [(t_start + dt, iterations)]

    except PicardConvergenceError:
        info.convergence_failures += 1
        if subdivision >= config.max_time_subdivisions:
            raise
        info.halving_events.append(float(t_start + dt))
        info.max_subdivision_depth = max(info.max_subdivision_depth, subdivision + 1)
        half_dt = 0.5 * dt
        temperature_mid, moisture_mid, first_substeps = _adaptive_picard_step(
            temperature_old,
            moisture_old,
            t_start,
            half_dt,
            environment,
            grid,
            parameters,
            config,
            info,
            subdivision + 1,
        )
        temperature_new, moisture_new, second_substeps = _adaptive_picard_step(
            temperature_mid,
            moisture_mid,
            t_start + half_dt,
            half_dt,
            environment,
            grid,
            parameters,
            config,
            info,
            subdivision + 1,
        )
        return temperature_new, moisture_new, first_substeps + second_substeps



def solve_coupled(
    environment: EnvironmentData,
    parameters: ModelParameters | None = None,
    config: SolverConfig | None = None,
    verbose: bool = False,
) -> SolverResult:
    params = parameters or ModelParameters()
    cfg = config or SolverConfig()
    cfg.validate()
    environment.validate_coverage(0.0, params.final_time)

    n_steps = int(round(params.final_time / cfg.dt))
    if not np.isclose(n_steps * cfg.dt, params.final_time, rtol=0.0, atol=1.0e-12):
        raise ValueError("final_time / dt must be an integer.")

    grid = create_grid(params.radius, cfg.dr)
    times = np.linspace(0.0, params.final_time, n_steps + 1)
    temperature = np.empty((n_steps + 1, grid.n_nodes), dtype=float)
    moisture = np.empty((n_steps + 1, grid.n_nodes), dtype=float)
    temperature[0, :] = params.initial_temperature_k
    moisture[0, :] = params.initial_moisture
    info = PicardInfo()

    start_time = perf_counter()
    report_every = max(1, n_steps // 20)
    for n in range(n_steps):
        temperature[n + 1], moisture[n + 1], accepted_substeps = _adaptive_picard_step(
            temperature_old=temperature[n],
            moisture_old=moisture[n],
            t_start=times[n],
            dt=cfg.dt,
            environment=environment,
            grid=grid,
            parameters=params,
            config=cfg,
            info=info,
        )
        info.accepted_substeps.append(len(accepted_substeps))
        info.nominal_iterations.append(sum(iterations for _, iterations in accepted_substeps))
        for substep_end, iterations in accepted_substeps:
            info.accepted_substep_end_times.append(substep_end)
            info.iterations_per_accepted_substep.append(iterations)
        if verbose and ((n + 1) % report_every == 0 or n + 1 == n_steps):

            print(f"  progress: {100.0 * (n + 1) / n_steps:5.1f}% ({n + 1}/{n_steps})", flush=True)

    elapsed = perf_counter() - start_time
    if np.any(~np.isfinite(temperature)) or np.any(~np.isfinite(moisture)):
        raise FloatingPointError("Coupled solver produced NaN or Inf.")

    return SolverResult(
        times=times,
        radii=grid.nodes,
        temperature=temperature,
        moisture=moisture,
        parameters=params,
        config=cfg,
        picard_info=info,
        elapsed_seconds=elapsed,
    )

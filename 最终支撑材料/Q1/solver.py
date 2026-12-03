from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import ModelParameters, SolverConfig
from .environment import EnvironmentData
from .grid import create_grid
from .heat import solve_temperature
from .moisture import MoistureSolveInfo, solve_moisture


@dataclass(frozen=True)
class Problem1Result:
    times: np.ndarray
    radii: np.ndarray
    temperature: np.ndarray
    moisture: np.ndarray
    parameters: ModelParameters
    config: SolverConfig
    moisture_info: MoistureSolveInfo

    @property
    def distances_cm(self) -> np.ndarray:
        return 100.0 * self.radii

    def extract(self, times, distances_cm) -> dict[str, np.ndarray]:
        time_indices = _indices_for(self.times, times)
        distance_indices = _indices_for(self.distances_cm, distances_cm)
        return {
            "temperature": self.temperature[np.ix_(time_indices, distance_indices)],
            "moisture": self.moisture[np.ix_(time_indices, distance_indices)],
        }


def _indices_for(grid: np.ndarray, requested) -> np.ndarray:
    indices = []
    for value in requested:
        matches = np.flatnonzero(np.isclose(grid, float(value), rtol=0.0, atol=1.0e-10))
        if len(matches) != 1:
            raise ValueError(f"Requested output coordinate {value} is not present on the grid.")
        indices.append(int(matches[0]))
    return np.asarray(indices, dtype=int)


def solve_problem1(
    environment_source: str | Path | EnvironmentData,
    parameters: ModelParameters | None = None,
    config: SolverConfig | None = None,
) -> Problem1Result:
    params = parameters or ModelParameters()
    cfg = config or SolverConfig()
    cfg.validate()

    environment = (
        environment_source
        if isinstance(environment_source, EnvironmentData)
        else EnvironmentData.from_excel(environment_source)
    )
    environment.validate_coverage(0.0, params.final_time)

    grid = create_grid(params.radius, cfg.dr)
    times_t, temperature = solve_temperature(params, environment, grid, cfg)
    times_c, moisture, moisture_info = solve_moisture(params, environment, grid, cfg)

    if not np.array_equal(times_t, times_c):
        raise RuntimeError("Temperature and moisture time grids do not match.")

    return Problem1Result(
        times=times_t,
        radii=grid.nodes,
        temperature=temperature,
        moisture=moisture,
        parameters=params,
        config=cfg,
        moisture_info=moisture_info,
    )


def sample_result_for_output(
    result: Problem1Result,
    output_dt: float,
    output_dr: float,
) -> Problem1Result:
    if output_dt <= 0 or output_dr <= 0:
        raise ValueError("output_dt and output_dr must be positive.")

    n_time = result.parameters.final_time / output_dt
    n_radius = result.parameters.radius / output_dr
    if not np.isclose(n_time, round(n_time), rtol=0.0, atol=1.0e-12):
        raise ValueError("final_time / output_dt must be an integer.")
    if not np.isclose(n_radius, round(n_radius), rtol=0.0, atol=1.0e-12):
        raise ValueError("radius / output_dr must be an integer.")

    output_times = np.linspace(0.0, result.parameters.final_time, int(round(n_time)) + 1)
    output_radii = np.linspace(0.0, result.parameters.radius, int(round(n_radius)) + 1)
    time_indices = _indices_for(result.times, output_times)
    radius_indices = _indices_for(result.radii, output_radii)

    return Problem1Result(
        times=result.times[time_indices],
        radii=result.radii[radius_indices],
        temperature=result.temperature[np.ix_(time_indices, radius_indices)],
        moisture=result.moisture[np.ix_(time_indices, radius_indices)],
        parameters=result.parameters,
        config=result.config,
        moisture_info=result.moisture_info,
    )


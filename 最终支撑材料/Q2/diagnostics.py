import numpy as np

from coupled_solver import PicardInfo, SolverResult
from environment import EnvironmentData
from grid import create_grid
from material_properties import (
    density,
    diffusivity,
    material_ranges,
    nodal_heat_capacity,
    specific_heat,
    thermal_conductivity,
)


def surface_residuals(result: SolverResult, environment: EnvironmentData) -> dict[str, float | list[float] | int]:
    grid = create_grid(result.parameters.radius, result.config.dr)
    dt = np.diff(result.times)
    t_next = result.times[1:]

    temperature_new = result.temperature[1:]
    temperature_old = result.temperature[:-1]
    moisture_new = result.moisture[1:]
    moisture_old = result.moisture[:-1]

    surface_capacity = (
        density(moisture_new[:, -1]) * specific_heat(moisture_new[:, -1])
    )
    face_conductivity = thermal_conductivity(
        0.5 * (moisture_new[:, -2] + moisture_new[:, -1])
    )
    heat_accumulation = surface_capacity * grid.volumes[-1] * (
        temperature_new[:, -1] - temperature_old[:, -1]
    ) / dt
    heat_internal = grid.face_areas[-1] * face_conductivity * (
        temperature_new[:, -2] - temperature_new[:, -1]
    ) / grid.dr
    heat_environment = grid.surface_area * result.parameters.heat_transfer_coefficient * (
        environment.temperature_kelvin_at(t_next) - temperature_new[:, -1]
    )
    heat_residual = heat_accumulation - heat_internal - heat_environment

    face_diffusivity = diffusivity(
        0.5 * (moisture_new[:, -2] + moisture_new[:, -1]),
        0.5 * (temperature_new[:, -2] + temperature_new[:, -1]),
    )
    moisture_accumulation = grid.volumes[-1] * (
        moisture_new[:, -1] - moisture_old[:, -1]
    ) / dt
    moisture_internal = grid.face_areas[-1] * face_diffusivity * (
        moisture_new[:, -2] - moisture_new[:, -1]
    ) / grid.dr
    moisture_environment = grid.surface_area * result.parameters.mass_transfer_coefficient * (
        environment.moisture_at(t_next) - moisture_new[:, -1]
    )
    moisture_residual = moisture_accumulation - moisture_internal - moisture_environment

    heat_index = int(np.argmax(np.abs(heat_residual)))
    moisture_index = int(np.argmax(np.abs(moisture_residual)))
    return {
        "heat_max": float(np.max(np.abs(heat_residual))),
        "heat_mean": float(np.mean(np.abs(heat_residual))),
        "heat_max_time": float(t_next[heat_index]),
        "moisture_max": float(np.max(np.abs(moisture_residual))),
        "moisture_mean": float(np.mean(np.abs(moisture_residual))),
        "moisture_max_time": float(t_next[moisture_index]),
        "halving_events": len(result.picard_info.halving_events),
    }


def material_diagnostics(result: SolverResult) -> dict[str, float | bool]:
    ranges = material_ranges(result.moisture, result.temperature)
    ranges["all_positive_and_finite"] = bool(
        np.all(np.isfinite(result.temperature))
        and np.all(np.isfinite(result.moisture))
        and ranges["rho_min"] > 0
        and ranges["cp_min"] > 0
        and ranges["k_min"] > 0
        and ranges["D_min"] > 0
    )
    return ranges


def physical_checks(result: SolverResult, environment: EnvironmentData) -> dict[str, bool | float]:
    tolerance = 1.0e-10
    finite = bool(np.all(np.isfinite(result.temperature)) and np.all(np.isfinite(result.moisture)))

    envelope_times = np.linspace(0.0, result.parameters.final_time, 1001)
    env_temperature_k = environment.temperature_kelvin_at(envelope_times)
    temperature_lower = min(result.parameters.initial_temperature_k, float(np.min(env_temperature_k))) - tolerance
    temperature_upper = max(result.parameters.initial_temperature_k, float(np.max(env_temperature_k))) + tolerance


    checks = {
        "finite": finite,
        "temperature_surface_ge_center": bool(
            np.all(result.temperature[:, -1] >= result.temperature[:, 0] - tolerance)
        ),
        "moisture_surface_le_center": bool(
            np.all(result.moisture[:, -1] <= result.moisture[:, 0] + tolerance)
        ),
        "temperature_within_environment_envelope": bool(
            np.all(result.temperature >= temperature_lower)
            and np.all(result.temperature <= temperature_upper)
        ),
        "moisture_positive": bool(np.all(result.moisture > 0.0)),
        "moisture_not_above_initial": bool(
            np.all(result.moisture <= result.parameters.initial_moisture + tolerance)
        ),
    }
    checks["all_passed"] = bool(all(checks.values()))
    checks["temperature_min"] = float(np.min(result.temperature))
    checks["temperature_max"] = float(np.max(result.temperature))
    checks["moisture_min"] = float(np.min(result.moisture))
    checks["moisture_max"] = float(np.max(result.moisture))
    return checks


def picard_statistics(info: PicardInfo, times: np.ndarray) -> dict[str, float | int | dict[str, int] | None]:
    iterations = np.asarray(info.iterations_per_accepted_substep, dtype=int)
    nominal_steps = len(info.accepted_substeps)
    accepted_substeps = int(sum(info.accepted_substeps))
    substep_counts, substep_frequencies = np.unique(
        np.asarray(info.accepted_substeps, dtype=int), return_counts=True
    ) if info.accepted_substeps else (np.array([], dtype=int), np.array([], dtype=int))
    substep_distribution = {
        str(int(count)): int(frequency)
        for count, frequency in zip(substep_counts, substep_frequencies)
    }
    base = {
        "nominal_steps": nominal_steps,
        "accepted_substeps": accepted_substeps,
        "halved_nominal_step_count": int(sum(count > 1 for count in info.accepted_substeps)),
        "substep_count_distribution": substep_distribution,
        "failed_attempts": info.convergence_failures,
        "convergence_failure_count": info.convergence_failures,
        "halving_event_count": len(info.halving_events),
        "max_subdivision_depth": info.max_subdivision_depth,
    }
    if len(iterations) == 0:
        base.update({
            "mean_iterations": 0.0,
            "median_iterations": 0.0,
            "max_iterations": 0,
            "max_iteration_time": None,
        })
        return base

    max_index = int(np.argmax(iterations))
    max_time = (
        float(info.accepted_substep_end_times[max_index])
        if max_index < len(info.accepted_substep_end_times)
        else None
    )
    base.update({
        "mean_iterations": float(np.mean(iterations)),
        "median_iterations": float(np.median(iterations)),
        "max_iterations": int(np.max(iterations)),
        "max_iteration_time": max_time,
    })
    return base



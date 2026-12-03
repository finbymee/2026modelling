from dataclasses import replace

import numpy as np

from config import ModelParameters, SolverConfig
from environment import EnvironmentData
from q3_solver import PicardInfo, SolverResult, solve


def solve_case(
    environment: EnvironmentData,
    parameters: ModelParameters,
    config: SolverConfig,
    scheme: str,
    label: str,
    verbose: bool = False,
) -> SolverResult:
    if verbose:
        print(f"Solving {label}: N={config.n_intervals}, late_dt={config.late_dt}, scheme={scheme}", flush=True)
    result = solve(environment, parameters, config, scheme=scheme, verbose=verbose, environment_label=label)
    if verbose:
        print(
            f"Finished {label}: td={result.drying_time_hours:.6f} h, runtime={result.runtime_seconds:.2f} s",
            flush=True,
        )
    return result


def picard_statistics(info: PicardInfo) -> dict:
    iterations = np.asarray(info.iterations_per_accepted_substep, dtype=int)
    substep_counts, substep_frequencies = np.unique(
        np.asarray(info.accepted_substeps, dtype=int), return_counts=True
    ) if info.accepted_substeps else (np.array([], dtype=int), np.array([], dtype=int))
    max_index = int(np.argmax(iterations)) if len(iterations) else None
    return {
        "nominal_steps": len(info.accepted_substeps),
        "accepted_substeps": int(sum(info.accepted_substeps)),
        "substep_count_distribution": {
            str(int(count)): int(frequency)
            for count, frequency in zip(substep_counts, substep_frequencies)
        },
        "halved_nominal_step_count": int(sum(count > 1 for count in info.accepted_substeps)),
        "mean_iterations": float(np.mean(iterations)) if len(iterations) else 0.0,
        "median_iterations": float(np.median(iterations)) if len(iterations) else 0.0,
        "max_iterations": int(np.max(iterations)) if len(iterations) else 0,
        "max_iteration_time": (
            float(info.accepted_substep_end_times[max_index])
            if max_index is not None and max_index < len(info.accepted_substep_end_times)
            else None
        ),
        "failed_attempts": info.failed_attempts,
        "halving_event_count": len(info.halving_events),
        "max_subdivision_depth": info.max_subdivision_depth,
    }


def robin_residuals(result: SolverResult) -> dict:
    info = result.picard_info
    return {
        "heat_max": info.max_heat_residual,
        "heat_max_time": info.max_heat_residual_time,
        "moisture_max": info.max_moisture_residual,
        "moisture_max_time": info.max_moisture_residual_time,
    }


def production_summary(result: SolverResult) -> dict:
    return {
        "production_configuration": {
            "N": result.config.n_intervals,
            "dr_m": result.all_radii[1] - result.all_radii[0],
            "dr_mm": (result.all_radii[1] - result.all_radii[0]) * 1000.0,
            "early_dt_s": result.config.early_dt,
            "early_end_s": result.config.early_end,
            "late_dt_s": result.config.late_dt,
            "scheme": result.scheme,
            "environment": result.environment_label,
        },
        "drying_time": {
            "seconds": result.drying_time,
            "hours": result.drying_time_hours,
            "final_critical_radius_m": result.final_critical_radius,
            "bracket": list(result.bracket),
        },
        "final_threshold_check": {
            "threshold": result.parameters.threshold_moisture,
            "previous_bracket_max_moisture": result.previous_bracket_max_moisture,
            "previous_bracket_satisfies_lower_bound": bool(
                result.previous_bracket_max_moisture >= result.parameters.threshold_moisture
            ),
            "final_max_moisture": result.final_max_moisture,
            "final_below_threshold": bool(
                result.final_max_moisture < result.parameters.threshold_moisture
            ),
            "final_max_moisture_unrounded": result.final_max_moisture,
            "rounded_display_may_show": round(result.final_max_moisture, 4),
        },
        "state_validity_checks": {
            "all_temperature_positive": bool(result.state_ranges["T_min_seen"] > 0.0),
            "all_moisture_positive": bool(result.state_ranges["C_min_seen"] > 0.0),
            "state_ranges": result.state_ranges,
        },
        "material_property_ranges": result.material_property_ranges,
        "picard_statistics": picard_statistics(result.picard_info),
        "robin_residuals": robin_residuals(result),
        "critical_radius_analysis": critical_radius_summary(result),
        "runtime_statistics": {
            "production_seconds": result.runtime_seconds,
        },
    }


def critical_radius_summary(result: SolverResult) -> dict:
    history = result.critical_history
    plateau_flags = np.asarray([bool(row[2]) for row in history])
    radii = np.asarray([np.nan if row[1] is None else float(row[1]) for row in history], dtype=float)
    valid = ~np.isnan(radii)
    center_after_plateau = bool(
        np.all(radii[valid][-min(10, np.sum(valid)):] == 0.0)
    ) if np.any(valid) else False
    return {
        "initial_plateau": bool(plateau_flags[0]) if len(plateau_flags) else False,
        "final_critical_radius_m": result.final_critical_radius,
        "center_controls_after_plateau": center_after_plateau,
        "maximum_set_size_final": int(history[-1][3]),
        "argmax_plateau_tolerance": result.config.argmax_plateau_tolerance,
    }


def compare_output_fields(production: SolverResult, reference: SolverResult) -> dict:
    common_end = min(production.drying_time, reference.drying_time)
    production_indices = [
        index for index, time_value in enumerate(production.times)
        if abs(time_value / 60.0 - round(time_value / 60.0)) < 1.0e-9 and time_value <= common_end
    ]
    reference_indices = [
        index for index, time_value in enumerate(reference.times)
        if abs(time_value / 60.0 - round(time_value / 60.0)) < 1.0e-9 and time_value <= common_end
    ]
    production_times = production.times[production_indices]
    reference_times = reference.times[reference_indices]
    if not np.allclose(production_times, reference_times, rtol=0.0, atol=1.0e-10):
        raise ValueError("Output time grids do not align for field comparison.")
    difference = np.abs(production.moisture[production_indices] - reference.moisture[reference_indices])
    flat_index = int(np.argmax(difference))
    time_local, radius_index = np.unravel_index(flat_index, difference.shape)
    rounded_production = np.round(production.moisture[production_indices], 4)
    rounded_reference = np.round(reference.moisture[reference_indices], 4)
    changed = rounded_production != rounded_reference
    return {
        "max_error": float(difference[time_local, radius_index]),
        "time_s": float(production_times[time_local]),
        "radius_m": float(production.radii[radius_index]),
        "number_of_rounded_cells_changed": int(np.sum(changed)),
        "number_of_output_rows_with_any_changed_cell": int(np.sum(np.any(changed, axis=1))),
        "number_of_compared_cells": int(difference.size),
        "number_of_compared_rows": int(difference.shape[0]),
    }


def observed_spatial_order(drying_times: dict[int, float]) -> dict:
    result = {}
    for n1, n2, n3 in [(100, 200, 400), (200, 400, 800), (400, 800, 1600), (800, 1600, 3200)]:
        e1 = abs(drying_times[n1] - drying_times[n2])
        e2 = abs(drying_times[n2] - drying_times[n3])
        result[f"{n1}-{n2}-{n3}"] = None if e1 == 0 or e2 == 0 else float(np.log2(e1 / e2))
    return result


def richardson_estimate(drying_times: dict[int, float]) -> dict:
    orders = observed_spatial_order(drying_times)
    p = orders.get("800-1600-3200")
    if p is None or p <= 0:
        return {"order": p, "estimate_hours": None, "used": False}
    estimate = drying_times[3200] + (drying_times[3200] - drying_times[1600]) / (2.0**p - 1.0)
    return {"order": p, "estimate_hours": float(estimate), "used": True}

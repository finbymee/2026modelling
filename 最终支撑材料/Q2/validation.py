from dataclasses import replace
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from config import ModelParameters, SolverConfig
from coupled_solver import SolverResult, solve_coupled
from diagnostics import (
    material_diagnostics,
    physical_checks,
    picard_statistics,
    surface_residuals,
)
from environment import EnvironmentData
from refined_validation import (
    compare_solutions,
    early_boundary_layer_analysis,
    paper_table_difference,
)


def representative_metrics(result: SolverResult, times=(1.0, 1800.0, 10800.0)) -> list[dict[str, float]]:
    metrics = []
    for time_value in times:
        matches = np.flatnonzero(np.isclose(result.times, time_value, rtol=0.0, atol=1.0e-10))
        if len(matches) != 1:
            raise ValueError(f"Reference time {time_value} is not on the result grid.")
        index = int(matches[0])
        metrics.append({
            "time_s": float(result.times[index]),
            "T_center_K": float(result.temperature[index, 0]),
            "T_surface_K": float(result.temperature[index, -1]),
            "T_center_C": float(result.temperature[index, 0] - 273.15),
            "T_surface_C": float(result.temperature[index, -1] - 273.15),
            "C_center": float(result.moisture[index, 0]),
            "C_surface": float(result.moisture[index, -1]),
        })
    return metrics


def _convergence_assessment(comparison: dict, config: SolverConfig, window: str) -> dict[str, Any]:
    errors = comparison[window]
    temperature_error = errors["temperature"]["error"]
    moisture_error = errors["moisture"]["error"]
    temperature_passed = temperature_error <= config.validation_temperature_tolerance
    moisture_passed = moisture_error <= config.validation_moisture_tolerance
    return {
        "temperature_error": temperature_error,
        "temperature_max_time_s": errors["temperature"]["time_s"],
        "temperature_max_radius_m": errors["temperature"]["radius_m"],
        "temperature_tolerance": config.validation_temperature_tolerance,
        "temperature_passed": bool(temperature_passed),
        "moisture_error": moisture_error,
        "moisture_max_time_s": errors["moisture"]["time_s"],
        "moisture_max_radius_m": errors["moisture"]["radius_m"],
        "moisture_tolerance": config.validation_moisture_tolerance,
        "moisture_passed": bool(moisture_passed),
        "passed": bool(temperature_passed and moisture_passed),
    }


def _solve_if_needed(
    environment: EnvironmentData,
    parameters: ModelParameters,
    config: SolverConfig,
    label: str,
    verbose: bool,
) -> SolverResult:
    if verbose:
        print(f"Solving {label}: dr={config.dr:.8g} m, dt={config.dt:.8g} s", flush=True)
    result = solve_coupled(environment, parameters, config, verbose=verbose)
    if verbose:
        print(
            f"Finished {label}: elapsed={result.elapsed_seconds:.3f} s, "
            f"max Picard iterations={result.picard_info.max_iterations}",
            flush=True,
        )
    return result


def run_validation(
    environment: EnvironmentData,
    parameters: ModelParameters | None = None,
    production_config: SolverConfig | None = None,
    verbose: bool = True,
    production_result: SolverResult | None = None,
    paper_difference_path: str | Path | None = None,
) -> tuple[dict[str, Any], SolverResult]:
    params = parameters or ModelParameters()
    config = production_config or SolverConfig()
    config.validate()
    environment.validate_coverage(0.0, params.final_time)
    total_start = perf_counter()

    if production_result is None:
        production = _solve_if_needed(environment, params, config, "production", verbose)
    else:
        production = production_result
        if production.config.dr != config.dr or production.config.dt != config.dt:
            raise ValueError("Provided production_result does not match production_config.")

    time_reference_config = replace(config, dt=0.0625)
    spatial_reference_config = replace(config, dr=3.125e-5, dt=config.dt)

    time_reference = _solve_if_needed(
        environment,
        params,
        time_reference_config,
        "time reference",
        verbose,
    )
    spatial_reference = _solve_if_needed(
        environment,
        params,
        spatial_reference_config,
        "spatial reference",
        verbose,
    )

    spatial_comparison = compare_solutions(
        production,
        spatial_reference,
        space_ratio=2,
        time_ratio=1,
        label=f"{config.dr * 1000:.6g} mm vs {spatial_reference.config.dr * 1000:.6g} mm",
    )
    temporal_comparison = compare_solutions(
        production,
        time_reference,
        space_ratio=1,
        time_ratio=2,
        label=f"{config.dt:.6g} s vs {time_reference.config.dt:.6g} s",
    )

    spatial_strict = _convergence_assessment(
        spatial_comparison, config, "strict_full_time_error"
    )
    spatial_paper = _convergence_assessment(
        spatial_comparison, config, "paper_window_error"
    )
    temporal_strict = _convergence_assessment(
        temporal_comparison, config, "strict_full_time_error"
    )
    temporal_paper = _convergence_assessment(
        temporal_comparison, config, "paper_window_error"
    )

    strict_full_time_convergence = {
        "spatial": spatial_strict,
        "temporal": temporal_strict,
        "passed": bool(spatial_strict["passed"] and temporal_strict["passed"]),
    }
    paper_window_convergence = {
        "spatial": spatial_paper,
        "temporal": temporal_paper,
        "passed": bool(spatial_paper["passed"] and temporal_paper["passed"]),
    }

    boundary_layer = early_boundary_layer_analysis(spatial_comparison, temporal_comparison)
    if paper_difference_path is not None:
        paper_sensitivity = paper_table_difference(
            production,
            spatial_reference,
            paper_difference_path,
            space_ratio=2,
        )
    else:
        paper_sensitivity = None

    selection_reason = (
        "The production configuration is fixed at dr=0.0625 mm and dt=0.125 s. "
        "The finer spatial and temporal cases are used only as validation references. "
        "Strict full-time convergence is evaluated separately from paper-window convergence; "
        "the reference cases do not overwrite production results."
    )

    total_elapsed = perf_counter() - total_start
    report: dict[str, Any] = {
        "numerical_settings": {
            "method": "Node-centered finite volume method",
            "time_scheme": "Backward Euler",
            "nonlinear_solver": "Jacobi-type Picard iteration",
            "production_dr_m": config.dr,
            "production_dr_mm": config.dr * 1000.0,
            "production_dt_s": config.dt,
            "reference_grid_m": spatial_reference.config.dr,
            "reference_grid_mm": spatial_reference.config.dr * 1000.0,
            "reference_dt_s": time_reference.config.dt,
            "output_dr_m": config.output_dr,
            "output_dt_s": config.output_dt,
            "temperature_tolerance": config.validation_temperature_tolerance,
            "moisture_tolerance": config.validation_moisture_tolerance,
            "picard_tolerance_temperature_K": config.picard_tolerance_temperature,
            "picard_tolerance_moisture": config.picard_tolerance_moisture,
            "picard_max_iterations_allowed": config.picard_max_iterations,
        },
        "spatial_refinement": {
            "comparison": spatial_comparison,
            "strict_full_time_convergence": spatial_strict,
            "paper_window_convergence": spatial_paper,
        },
        "time_refinement": {
            "comparison": temporal_comparison,
            "strict_full_time_convergence": temporal_strict,
            "paper_window_convergence": temporal_paper,
        },
        "strict_full_time_error": {
            "spatial_temperature": spatial_comparison["strict_full_time_error"]["temperature"],
            "spatial_moisture": spatial_comparison["strict_full_time_error"]["moisture"],
            "temporal_temperature": temporal_comparison["strict_full_time_error"]["temperature"],
            "temporal_moisture": temporal_comparison["strict_full_time_error"]["moisture"],
        },
        "paper_window_error": {
            "spatial_temperature": spatial_comparison["paper_window_error"]["temperature"],
            "spatial_moisture": spatial_comparison["paper_window_error"]["moisture"],
            "temporal_temperature": temporal_comparison["paper_window_error"]["temperature"],
            "temporal_moisture": temporal_comparison["paper_window_error"]["moisture"],
        },
        "strict_full_time_convergence": strict_full_time_convergence,
        "paper_window_convergence": paper_window_convergence,
        "strict_full_time_convergence_passed": strict_full_time_convergence["passed"],
        "paper_window_convergence_passed": paper_window_convergence["passed"],
        "early_boundary_layer_analysis": boundary_layer,
        "paper_table_sensitivity": paper_sensitivity,
        "final_production_grid": {
            "dr_m": config.dr,
            "dr_mm": config.dr * 1000.0,
        },
        "reference_grid": {
            "dr_m": spatial_reference.config.dr,
            "dr_mm": spatial_reference.config.dr * 1000.0,
        },
        "final_time_step": config.dt,
        "reference_time_step": time_reference.config.dt,
        "selection_reason": selection_reason,
        "final_recommended_configuration": {
            "dr_m": config.dr,
            "dr_mm": config.dr * 1000.0,
            "dt_s": config.dt,
            "output_dr_m": config.output_dr,
            "output_dt_s": config.output_dt,
            "reason": selection_reason,
        },
        "physical_checks": physical_checks(production, environment),
        "material_property_ranges": material_diagnostics(production),
        "surface_residuals": surface_residuals(production, environment),
        "picard_statistics": picard_statistics(production.picard_info, production.times),
        "runtime_statistics": {
            "production_elapsed_seconds": production.elapsed_seconds,
            "time_reference_elapsed_seconds": time_reference.elapsed_seconds,
            "spatial_reference_elapsed_seconds": spatial_reference.elapsed_seconds,
            "total_validation_elapsed_seconds": total_elapsed,
        },
        "final_representative_metrics": representative_metrics(production),
    }
    return report, production

import gc
import json
import pickle
from dataclasses import replace
from pathlib import Path

import numpy as np
from openpyxl import load_workbook

from config import ModelParameters, ProjectPaths, SolverConfig
from environment import EnvironmentData
from material_properties import diffusivity
from output_writer import write_numerical_summary, write_paper_table5, write_result3_xlsx
from q3_solver import SolverResult
from validation import (
    compare_output_fields,
    observed_spatial_order,
    production_summary,
    richardson_estimate,
    solve_case,
)

GRID_CASES = (100, 200, 400, 800, 1600, 3200)
LATE_DT_CASES = (1.0, 2.0, 5.0, 10.0, 30.0, 60.0)
BE_CASES = (1.0, 5.0, 30.0)


def save_checkpoint(result: SolverResult, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as file:
        pickle.dump(result, file, protocol=pickle.HIGHEST_PROTOCOL)


def load_checkpoint(path: str | Path) -> SolverResult:
    with Path(path).open("rb") as file:
        result = pickle.load(file)
    if not isinstance(result, SolverResult):
        raise TypeError(f"Invalid checkpoint: {path}")
    return result


def _summary_case(result: SolverResult) -> dict:
    return {
        "N": result.config.n_intervals,
        "late_dt_s": result.config.late_dt,
        "scheme": result.scheme,
        "environment": result.environment_label,
        "td_seconds": result.drying_time,
        "td_hours": result.drying_time_hours,
        "final_max_moisture": result.final_max_moisture,
        "critical_radius_m": result.final_critical_radius,
        "center_moisture": float(result.final_moisture[0]),
        "surface_moisture": float(result.final_moisture[-1]),
        "runtime_seconds": result.runtime_seconds,
        "picard_max_iterations": result.picard_info.max_iterations,
        "failed_attempts": result.picard_info.failed_attempts,
        "halving_events": len(result.picard_info.halving_events),
    }


def _grid_study(environment, parameters, base_config, verbose) -> tuple[dict, dict[int, SolverResult]]:
    results = {}
    cases = []
    for n in GRID_CASES:
        result = solve_case(
            environment,
            parameters,
            replace(base_config, n_intervals=n),
            "bdf2",
            f"grid N={n}",
            verbose,
        )
        results[n] = result
        cases.append(_summary_case(result))
        gc.collect()
    reference = results[GRID_CASES[-1]]
    production = results[1600]
    drying_times = {n: results[n].drying_time_hours for n in GRID_CASES}
    for case in cases:
        case["td_error_vs_reference_hours"] = abs(case["td_hours"] - reference.drying_time_hours)
    return {
        "cases": cases,
        "drying_times_hours": {str(n): drying_times[n] for n in GRID_CASES},
        "reference_N": GRID_CASES[-1],
        "production_N": 1600,
        "td_error_production_vs_reference_hours": abs(
            production.drying_time_hours - reference.drying_time_hours
        ),
        "observed_spatial_order": observed_spatial_order(drying_times),
        "richardson": richardson_estimate(drying_times),
        "field_convergence_production_vs_reference": compare_output_fields(production, reference),
    }, results


def _time_step_study(environment, parameters, base_config, verbose) -> dict:
    reference = solve_case(
        environment,
        parameters,
        replace(base_config, late_dt=1.0),
        "bdf2",
        "time reference dt_late=1s",
        verbose,
    )
    cases = []
    for dt_late in LATE_DT_CASES:
        result = solve_case(
            environment,
            parameters,
            replace(base_config, late_dt=dt_late),
            "bdf2",
            f"BDF2 dt_late={dt_late:g}s",
            verbose,
        )
        field = compare_output_fields(result, reference)
        cases.append({
            **_summary_case(result),
            "td_error_vs_reference_hours": abs(result.drying_time_hours - reference.drying_time_hours),
            "field_error_vs_reference": field,
        })
        gc.collect()
    return {
        "reference_late_dt_s": 1.0,
        "production_late_dt_s": base_config.late_dt,
        "cases": cases,
    }


def _be_bdf2_study(environment, parameters, base_config, verbose) -> dict:
    cases = []
    for dt_late in BE_CASES:
        bdf2 = solve_case(
            environment,
            parameters,
            replace(base_config, late_dt=dt_late),
            "bdf2",
            f"BDF2 dt_late={dt_late:g}s",
            verbose,
        )
        be = solve_case(
            environment,
            parameters,
            replace(base_config, late_dt=dt_late),
            "be",
            f"BE dt_late={dt_late:g}s",
            verbose,
        )
        cases.append({
            "late_dt_s": dt_late,
            "bdf2": _summary_case(bdf2),
            "be": _summary_case(be),
            "td_difference_hours": abs(bdf2.drying_time_hours - be.drying_time_hours),
            "field_difference": compare_output_fields(bdf2, be),
        })
        gc.collect()
    return {
        "note": "For a fixed Picard iteration, BE and BDF2 lead to tridiagonal systems of the same size and comparable linear-solve cost; BDF2 requires one additional history state.",
        "cases": cases,
    }


def _environment_study(environment, parameters, base_config, production, paths, verbose) -> dict:
    tail_start = max(0.0, environment.attachment_end_time - 3600.0)
    tail_temperature, tail_moisture = environment.tail_average(tail_start)
    cases = [{
        "case": "baseline",
        "long_T_C": 50.0,
        "long_C": 0.05,
        "td_hours": production.drying_time_hours,
        "td_difference_hours": 0.0,
        "runtime_seconds": production.runtime_seconds,
    }]

    sensitivity_cases = [
        ("attachment_tail_average", tail_temperature, tail_moisture, 0.0),
        ("T_minus_1C", 49.0, 0.05, 0.0),
        ("T_plus_1C", 51.0, 0.05, 0.0),
        ("C_minus_0.005", 50.0, 0.045, 0.0),
        ("C_plus_0.005", 50.0, 0.055, 0.0),
        ("smooth_transition_300s", 50.0, 0.05, 300.0),
    ]
    for label, temperature, moisture, transition_width in sensitivity_cases:
        env = EnvironmentData.from_excel(
            paths.data_file,
            long_temperature_celsius=temperature,
            long_moisture=moisture,
            transition_width=transition_width,
        )
        result = solve_case(
            env,
            parameters,
            base_config,
            "bdf2",
            f"environment {label}",
            verbose,
        )
        cases.append({
            "case": label,
            "long_T_C": temperature,
            "long_C": moisture,
            "transition_width_s": transition_width,
            "td_hours": result.drying_time_hours,
            "td_difference_hours": abs(result.drying_time_hours - production.drying_time_hours),
            "runtime_seconds": result.runtime_seconds,
        })
        gc.collect()
    return {
        "tail_average_start_s": tail_start,
        "tail_average_T_C": tail_temperature,
        "tail_average_C": tail_moisture,
        "note": "A ±1°C perturbation is introduced as a sensitivity scenario for the assumed long-term chamber temperature.",
        "cases": cases,
    }


def _material_diagnostics(result: SolverResult) -> dict:
    initial_C = 2.55
    initial_T = 301.15
    final_C = float(result.final_moisture[-1])
    final_T = float(result.final_temperature[-1])
    D_initial = float(diffusivity(np.array([initial_C]), np.array([initial_T]))[0])
    D_final_surface = float(diffusivity(np.array([final_C]), np.array([final_T]))[0])
    D_initial_at_323 = float(diffusivity(np.array([initial_C]), np.array([323.15]))[0])
    D_final_at_323 = float(diffusivity(np.array([final_C]), np.array([323.15]))[0])
    return {
        "comparison_A_same_T_323K": {
            "reference_C": initial_C,
            "final_C": final_C,
            "D_reference": D_initial_at_323,
            "D_final": D_final_at_323,
            "ratio_final_to_initial": D_final_at_323 / D_initial_at_323,
        },
        "comparison_B_actual_states": {
            "initial_C": initial_C,
            "initial_T_K": initial_T,
            "final_surface_C": final_C,
            "final_surface_T_K": final_T,
            "D_initial": D_initial,
            "D_final_surface": D_final_surface,
            "ratio_final_to_initial": D_final_surface / D_initial,
        },
        "late_mass_transfer_biot": {
            "definition": "Bi_m = h_m L_c / D(C_s,T_s)",
            "characteristic_length": "L_c = R",
            "value": float(result.parameters.mass_transfer_coefficient * result.parameters.radius / D_final_surface),
        },
    }


def _old_result_comparison(old_path: Path, new_result: SolverResult) -> dict:
    workbook = load_workbook(old_path, read_only=False, data_only=True)
    worksheet = workbook["水分浓度"]
    rows = list(worksheet.iter_rows(min_row=2, values_only=True))
    old_times = [float(row[0]) for row in rows]
    old_td = old_times[-1]
    max_difference = 0.0
    compared = 0
    new_time_lookup = {float(time_value): index for index, time_value in enumerate(new_result.times)}
    for old_time, row in zip(old_times, rows):
        new_index = new_time_lookup.get(old_time)
        if new_index is None:
            matches = np.flatnonzero(np.isclose(new_result.times, old_time, rtol=0.0, atol=1.0e-8))
            if len(matches) != 1:
                continue
            new_index = int(matches[0])
        for column_index, old_cell in enumerate(row[1:]):
            old_value = float(old_cell)
            new_value = float(new_result.moisture[new_index, column_index])
            max_difference = max(max_difference, abs(old_value - new_value))
            compared += 1
    workbook.close()
    return {
        "old_file": str(old_path),
        "old_td_seconds": old_td,
        "old_td_hours": old_td / 3600.0,
        "new_td_seconds": new_result.drying_time,
        "new_td_hours": new_result.drying_time_hours,
        "td_difference_hours": abs(new_result.drying_time_hours - old_td / 3600.0),
        "max_abs_delta_C": max_difference,
        "compared_cells": compared,
    }


def run_full_study(verbose=True) -> tuple[dict, SolverResult]:
    paths = ProjectPaths()
    parameters = ModelParameters()
    config = SolverConfig()
    environment = EnvironmentData.from_excel(paths.data_file)

    production = solve_case(
        environment,
        parameters,
        config,
        "bdf2",
        "production N=1600 staged BDF2",
        verbose,
    )
    grid_report, grid_results = _grid_study(environment, parameters, config, verbose)
    time_report = _time_step_study(environment, parameters, config, verbose)
    be_report = _be_bdf2_study(environment, parameters, config, verbose)
    environment_report = _environment_study(
        environment, parameters, config, production, paths, verbose
    )

    report = production_summary(production)
    report.update({
        "grid_convergence": grid_report,
        "observed_spatial_order": grid_report["observed_spatial_order"],
        "richardson_estimate": grid_report["richardson"],
        "time_step_convergence": time_report,
        "field_convergence": {
            "spatial_production_vs_reference": grid_report[
                "field_convergence_production_vs_reference"
            ],
            "time_cases_vs_reference": time_report["cases"],
        },
        "be_vs_bdf2_comparison": be_report,
        "environment_sensitivity": environment_report,
        "material_interpretation_diagnostics": _material_diagnostics(production),
        "old_vs_hardened": _old_result_comparison(paths.before_hardening_file, production),
    })
    return report, production


def write_all_outputs(report: dict, production: SolverResult) -> None:
    paths = ProjectPaths()
    hardened = write_result3_xlsx(production, paths.hardened_result_file)
    final = write_result3_xlsx(production, paths.result_file)
    paper = write_paper_table5(production, paths.paper_table_file)
    summary = write_numerical_summary(report, paths.numerical_summary_file)
    paths.validation_report_file.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"result3_hardened.xlsx: {hardened}")
    print(f"result3.xlsx: {final}")
    print(f"paper_table5.csv: {paper}")
    print(f"numerical_summary.txt: {summary}")
    print(f"validation_report.json: {paths.validation_report_file}")

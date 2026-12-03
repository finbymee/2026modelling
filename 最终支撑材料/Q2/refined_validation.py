import csv
from pathlib import Path

import numpy as np

from config import REFERENCE_TIMES
from coupled_solver import SolverResult

PAPER_START_TIME = 1800.0
PAPER_TIMES = np.array([1800.0, 3600.0, 5400.0, 7200.0, 9000.0, 10800.0])
PAPER_RADII = np.array([0.0, 0.005, 0.010, 0.015, 0.020])


def indices_for(grid: np.ndarray, values: np.ndarray) -> np.ndarray:
    indices = []
    for value in values:
        matches = np.flatnonzero(np.isclose(grid, float(value), rtol=0.0, atol=1.0e-10))
        if len(matches) != 1:
            raise ValueError(f"Coordinate {value} is not present on the grid.")
        indices.append(int(matches[0]))
    return np.asarray(indices, dtype=int)


def compare_solutions(
    coarse: SolverResult,
    fine: SolverResult,
    space_ratio: int,
    time_ratio: int,
    label: str,
) -> dict:
    if not np.allclose(fine.radii[::space_ratio], coarse.radii, rtol=0.0, atol=1.0e-14):
        raise ValueError("Radial grids do not align for refinement comparison.")
    if not np.allclose(fine.times[::time_ratio], coarse.times, rtol=0.0, atol=1.0e-14):
        raise ValueError("Time grids do not align for refinement comparison.")

    fine_temperature = fine.temperature[::time_ratio, ::space_ratio]
    fine_moisture = fine.moisture[::time_ratio, ::space_ratio]
    temperature_difference = np.abs(fine_temperature - coarse.temperature)
    moisture_difference = np.abs(fine_moisture - coarse.moisture)

    strict = {
        "temperature": _max_in_time_range(temperature_difference, coarse, 0.0, True),
        "moisture": _max_in_time_range(moisture_difference, coarse, 0.0, True),
    }
    paper = {
        "temperature": _max_in_time_range(temperature_difference, coarse, PAPER_START_TIME, False),
        "moisture": _max_in_time_range(moisture_difference, coarse, PAPER_START_TIME, False),
    }

    representative = []

    for time_value in REFERENCE_TIMES:
        index = indices_for(coarse.times, np.array([time_value]))[0]
        representative.append({
            "time_s": float(time_value),
            "temperature_full_field_error": float(np.max(temperature_difference[index])),
            "temperature_max_radius_m": float(coarse.radii[int(np.argmax(temperature_difference[index]))]),
            "moisture_full_field_error": float(np.max(moisture_difference[index])),
            "moisture_max_radius_m": float(coarse.radii[int(np.argmax(moisture_difference[index]))]),
        })

    return {
        "label": label,
        "space_ratio": space_ratio,
        "time_ratio": time_ratio,
        "strict_full_time_error": strict,
        "paper_window_error": paper,
        "representative_times": representative,

    }


def _max_in_time_range(
    difference: np.ndarray,
    coarse: SolverResult,
    start_time: float,
    exclude_initial: bool,
) -> dict:
    if exclude_initial:
        indices = np.flatnonzero(coarse.times > 0.0)
    else:
        indices = np.flatnonzero(coarse.times >= start_time)
    if len(indices) == 0:
        raise ValueError("No time levels available for error evaluation.")
    subset = difference[indices]
    flat_index = int(np.argmax(subset))
    time_local, radius_index = np.unravel_index(flat_index, subset.shape)
    time_index = int(indices[time_local])
    return {
        "error": float(subset[time_local, radius_index]),
        "time_s": float(coarse.times[time_index]),
        "radius_m": float(coarse.radii[radius_index]),
    }


def early_boundary_layer_analysis(spatial: dict, temporal: dict) -> dict:
    analyses = {}
    for name, comparison in [("spatial", spatial), ("temporal", temporal)]:
        moisture = comparison["strict_full_time_error"]["moisture"]
        strict_error = moisture["error"]
        paper_error = comparison["paper_window_error"]["moisture"]["error"]

        early_surface = moisture["time_s"] <= 5.0 and moisture["radius_m"] >= 0.9 * 0.020
        localized = early_surface and paper_error < strict_error
        analyses[name] = {
            "max_moisture_error_time_s": moisture["time_s"],
            "max_moisture_error_radius_m": moisture["radius_m"],
            "early_surface_concentration": bool(early_surface),
            "paper_error_much_smaller_than_full_error": bool(paper_error < strict_error),
            "error_ratio_paper_to_full": float(paper_error / strict_error) if strict_error > 0 else 0.0,
            "localized_early_surface_error": bool(localized),
        }

    combined = analyses["spatial"]
    if combined["localized_early_surface_error"]:
        statement = (
            "The dominant spatial discretization error occurs within the first few seconds "
            "near the surface because of the initially thin moisture diffusion boundary layer. "
            "The error rapidly decays as the boundary layer develops. This does not imply "
            "complete grid independence in the strict full-time sense."
        )
    else:
        statement = (
            "The maximum error is not fully localized to the first few seconds near the surface; "
            "the strict full-time and paper-window errors are reported separately without "
            "claiming complete grid independence."
        )
    analyses["statement"] = statement
    return analyses


def paper_table_difference(
    production: SolverResult,
    reference: SolverResult,
    output_path: str | Path,
    space_ratio: int,
) -> dict:
    if not np.allclose(reference.radii[::space_ratio], production.radii, rtol=0.0, atol=1.0e-14):
        raise ValueError("Production and reference radial grids do not align.")
    if not np.allclose(reference.times, production.times, rtol=0.0, atol=1.0e-14):
        raise ValueError("Paper table sensitivity requires the same time step.")

    time_indices = indices_for(production.times, PAPER_TIMES)
    production_radius_indices = indices_for(production.radii, PAPER_RADII)
    reference_radius_indices = indices_for(reference.radii, PAPER_RADII)

    rows = []
    max_temperature = {"error": -1.0, "time_h": None, "radius_cm": None}
    max_moisture = {"error": -1.0, "time_h": None, "radius_cm": None}
    changed_temperature = 0
    changed_moisture = 0

    for time_index in time_indices:
        time_h = production.times[time_index] / 3600.0
        for p_index, r_index in zip(production_radius_indices, reference_radius_indices):
            t_old = production.temperature[time_index, p_index] - 273.15
            t_ref = reference.temperature[time_index, r_index] - 273.15
            c_old = production.moisture[time_index, p_index]
            c_ref = reference.moisture[time_index, r_index]
            delta_t = t_ref - t_old
            delta_c = c_ref - c_old
            radius_cm = production.radii[p_index] * 100.0

            if abs(delta_t) > max_temperature["error"]:
                max_temperature = {
                    "error": float(abs(delta_t)),
                    "time_h": float(time_h),
                    "radius_cm": float(radius_cm),
                }
            if abs(delta_c) > max_moisture["error"]:
                max_moisture = {
                    "error": float(abs(delta_c)),
                    "time_h": float(time_h),
                    "radius_cm": float(radius_cm),
                }
            if f"{t_old:.4f}" != f"{t_ref:.4f}":
                changed_temperature += 1
            if f"{c_old:.4f}" != f"{c_ref:.4f}":
                changed_moisture += 1

            rows.append([
                f"{time_h:.4f}",
                f"{radius_cm:.4f}",
                f"{t_old:.4f}",
                f"{t_ref:.4f}",
                f"{delta_t:.8f}",
                f"{c_old:.4f}",
                f"{c_ref:.4f}",
                f"{delta_c:.8f}",
            ])

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow([
            "time_h",
            "radius_cm",
            "T_old",
            "T_reference",
            "delta_T",
            "C_old",
            "C_reference",
            "delta_C",
        ])
        writer.writerows(rows)

    return {
        "file": str(output_path),
        "max_abs_delta_T": max_temperature,
        "max_abs_delta_C": max_moisture,
        "rounded_temperature_cells_changed": changed_temperature,
        "rounded_moisture_cells_changed": changed_moisture,
        "total_variable_cells": len(time_indices) * len(PAPER_RADII),
    }

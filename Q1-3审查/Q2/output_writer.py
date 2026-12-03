import csv
from pathlib import Path

import numpy as np
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from coupled_solver import SolverResult
from material_properties import density, diffusivity, specific_heat, thermal_conductivity


def subsample_result(result: SolverResult, output_dt: float, output_dr: float) -> SolverResult:
    if output_dt <= 0 or output_dr <= 0:
        raise ValueError("output_dt and output_dr must be positive.")
    n_time = result.parameters.final_time / output_dt
    n_radius = result.parameters.radius / output_dr
    if not np.isclose(n_time, round(n_time), rtol=0.0, atol=1e-12):
        raise ValueError("final_time / output_dt must be an integer.")
    if not np.isclose(n_radius, round(n_radius), rtol=0.0, atol=1e-12):
        raise ValueError("radius / output_dr must be an integer.")
    output_times = np.linspace(0.0, result.parameters.final_time, int(round(n_time)) + 1)
    output_radii = np.linspace(0.0, result.parameters.radius, int(round(n_radius)) + 1)
    time_indices = _indices_for(result.times, output_times)
    radius_indices = _indices_for(result.radii, output_radii)
    return SolverResult(
        times=result.times[time_indices],
        radii=result.radii[radius_indices],
        temperature=result.temperature[np.ix_(time_indices, radius_indices)],
        moisture=result.moisture[np.ix_(time_indices, radius_indices)],
        parameters=result.parameters,
        config=result.config,
        picard_info=result.picard_info,
        elapsed_seconds=result.elapsed_seconds,
    )


def _indices_for(grid: np.ndarray, requested: np.ndarray) -> np.ndarray:
    indices = []
    for value in requested:
        position = int(np.searchsorted(grid, value))
        candidates = [candidate for candidate in (position - 1, position) if 0 <= candidate < len(grid)]
        matches = [
            candidate for candidate in candidates
            if np.isclose(grid[candidate], value, rtol=0.0, atol=1.0e-10)
        ]
        if len(matches) != 1:
            raise ValueError(f"Output coordinate {value} is not present on the computational grid.")
        indices.append(matches[0])
    return np.asarray(indices, dtype=int)



def write_result_xlsx(result: SolverResult, path: str | Path, output_dt: float, output_dr: float) -> Path:
    output = subsample_result(result, output_dt, output_dr)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    workbook = Workbook()
    temperature_sheet = workbook.active
    temperature_sheet.title = "温度"
    moisture_sheet = workbook.create_sheet("水分浓度")
    keep = output.times > 0.0  # 题目模板从 t=1 s 开始, 不含初始行
    _write_sheet(temperature_sheet, output.times[keep], output.radii, (output.temperature - 273.15)[keep])
    _write_sheet(moisture_sheet, output.times[keep], output.radii, output.moisture[keep])
    workbook.save(path)
    workbook.close()
    return path


def _write_sheet(worksheet, times: np.ndarray, radii: np.ndarray, values: np.ndarray) -> None:
    worksheet.cell(1, 1, "时间\\到药材中心的距离")
    for column, radius in enumerate(radii, start=2):
        worksheet.cell(1, column, round(float(100.0 * radius), 4))
    for row, time_value in enumerate(times, start=2):
        worksheet.cell(row, 1, int(round(float(time_value))))
        for column, value in enumerate(values[row - 2], start=2):
            worksheet.cell(row, column, round(float(value), 4))

    fill = PatternFill(fill_type="solid", fgColor="D9EAF7")
    for cell in worksheet[1]:
        cell.font = Font(bold=True)
        cell.fill = fill
        cell.alignment = Alignment(horizontal="center")
    for row in worksheet.iter_rows(min_row=2, min_col=2):
        for cell in row:
            cell.number_format = "0.0000"
    worksheet.column_dimensions["A"].width = 18
    for column in range(2, worksheet.max_column + 1):
        worksheet.column_dimensions[get_column_letter(column)].width = 12
    worksheet.freeze_panes = "B2"


def write_paper_tables_csv(result: SolverResult, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    times = np.array([1800.0, 3600.0, 5400.0, 7200.0, 9000.0, 10800.0])
    radii = np.array([0.0, 0.005, 0.010, 0.015, 0.020])
    time_indices = _indices_for(result.times, times)
    radius_indices = _indices_for(result.radii, radii)

    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(["variable", "time_h", "r_0_cm", "r_0.5_cm", "r_1.0_cm", "r_1.5_cm", "r_2.0_cm"])
        for variable, values, offset in [
            ("temperature_C", result.temperature, -273.15),
            ("moisture_kg_per_kg", result.moisture, 0.0),
        ]:
            for time_index in time_indices:
                row_values = values[time_index, radius_indices] + offset
                writer.writerow([
                    variable,
                    f"{float(result.times[time_index] / 3600.0):.4f}",
                    *[f"{float(value):.4f}" for value in row_values],
                ])

    return path


def write_numerical_summary(report: dict, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    settings = report["numerical_settings"]
    final = report["final_recommended_configuration"]
    lines = [
        "Q2 Numerical Summary",
        "====================",
        f"Method: {settings['method']}",
        f"Time scheme: {settings['time_scheme']}",
        f"Nonlinear solver: {settings['nonlinear_solver']}",
        f"Final dr: {final['dr_m']:.8g} m ({final['dr_mm']:.4f} mm)",
        f"Final dt: {final['dt_s']:.8g} s",
        f"Output dr: {settings['output_dr_m']:.8g} m",
        f"Output dt: {settings['output_dt_s']:.8g} s",
        f"Picard max iterations: {report['picard_statistics']['max_iterations']}",
        f"Halving events: {report['picard_statistics']['halving_event_count']}",
        f"Heat residual max: {report['surface_residuals']['heat_max']:.6e}",
        f"Moisture residual max: {report['surface_residuals']['moisture_max']:.6e}",
        f"Physical checks passed: {report['physical_checks']['all_passed']}",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def make_figures(result: SolverResult, figures_dir: str | Path) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    paths = []

    distance_cm = 100.0 * result.radii
    selected_distances = np.array([0.0, 0.5, 1.0, 1.5, 2.0])
    selected_radii = selected_distances / 100.0
    radius_indices = _indices_for(result.radii, selected_radii)
    profile_times = np.array([1.0, 300.0, 1800.0, 3600.0, 7200.0, 10800.0])
    profile_times = profile_times[profile_times <= result.parameters.final_time]
    if len(profile_times) == 0:
        profile_times = np.array([result.parameters.final_time])
    time_indices = _indices_for(result.times, profile_times)


    def save(fig, name):
        path = figures_dir / name
        fig.tight_layout()
        fig.savefig(path, dpi=180)
        plt.close(fig)
        paths.append(path)

    fig, ax = plt.subplots(figsize=(8, 5))
    for index, distance in zip(radius_indices, selected_distances):
        ax.plot(result.times / 3600.0, result.temperature[:, index] - 273.15, label=f"r={distance:.1f} cm")
    ax.set_xlabel("Time (h)")
    ax.set_ylabel("Temperature (°C)")
    ax.set_title("Temperature history at selected radial positions")
    ax.grid(True, alpha=0.3)
    ax.legend()
    save(fig, "temperature_vs_time.png")

    fig, ax = plt.subplots(figsize=(8, 5))
    for index, distance in zip(radius_indices, selected_distances):
        ax.plot(result.times / 3600.0, result.moisture[:, index], label=f"r={distance:.1f} cm")
    ax.set_xlabel("Time (h)")
    ax.set_ylabel("Moisture (kg/kg)")
    ax.set_title("Moisture history at selected radial positions")
    ax.grid(True, alpha=0.3)
    ax.legend()
    save(fig, "moisture_vs_time.png")

    fig, ax = plt.subplots(figsize=(8, 5))
    for index in time_indices:
        ax.plot(distance_cm, result.temperature[index] - 273.15, label=f"t={result.times[index]:.0f} s")
    ax.set_xlabel("Radius (cm)")
    ax.set_ylabel("Temperature (°C)")
    ax.set_title("Radial temperature profiles")
    ax.grid(True, alpha=0.3)
    ax.legend()
    save(fig, "temperature_profiles.png")

    fig, ax = plt.subplots(figsize=(8, 5))
    for index in time_indices:
        ax.plot(distance_cm, result.moisture[index], label=f"t={result.times[index]:.0f} s")
    ax.set_xlabel("Radius (cm)")
    ax.set_ylabel("Moisture (kg/kg)")
    ax.set_title("Radial moisture profiles")
    ax.grid(True, alpha=0.3)
    ax.legend()
    save(fig, "moisture_profiles.png")

    center_c = result.moisture[:, 0]
    surface_c = result.moisture[:, -1]
    center_t = result.temperature[:, 0]
    surface_t = result.temperature[:, -1]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    axes[0, 0].plot(result.times / 3600.0, density(center_c), label="center")
    axes[0, 0].plot(result.times / 3600.0, density(surface_c), label="surface")
    axes[0, 0].set_title("Density")
    axes[0, 0].set_ylabel("kg/m³")
    axes[0, 1].plot(result.times / 3600.0, specific_heat(center_c), label="center")
    axes[0, 1].plot(result.times / 3600.0, specific_heat(surface_c), label="surface")
    axes[0, 1].set_title("Specific heat")
    axes[0, 1].set_ylabel("J/(kg·K)")
    axes[1, 0].plot(result.times / 3600.0, thermal_conductivity(center_c), label="center")
    axes[1, 0].plot(result.times / 3600.0, thermal_conductivity(surface_c), label="surface")
    axes[1, 0].set_title("Thermal conductivity")
    axes[1, 0].set_ylabel("W/(m·K)")
    axes[1, 1].semilogy(result.times / 3600.0, diffusivity(center_c, center_t), label="center")
    axes[1, 1].semilogy(result.times / 3600.0, diffusivity(surface_c, surface_t), label="surface")
    axes[1, 1].set_title("Diffusivity")
    axes[1, 1].set_ylabel("m²/s")
    for axis in axes.flat:
        axis.grid(True, alpha=0.3)
        axis.legend()
        axis.set_xlabel("Time (h)")
    save(fig, "material_properties.png")

    return paths

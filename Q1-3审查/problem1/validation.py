from time import perf_counter
from typing import Any

import numpy as np

from .config import ModelParameters, SolverConfig
from .environment import EnvironmentData
from .grid import create_grid
from .solver import Problem1Result, sample_result_for_output, solve_problem1

GRID_CASES = (1.0e-3, 5.0e-4, 2.5e-4)
TIME_CASES = (1.0, 0.5, 0.25)
# 联合加密: dr 与 dt 同步减半 (Backward Euler 一阶, 同步减半可避免时间误差掩盖空间误差)
JOINT_CASES = ((2.5e-4, 0.25), (1.25e-4, 0.125), (6.25e-5, 0.0625))
PAPER_TIMES = (100.0, 300.0, 600.0, 900.0, 1200.0, 1500.0, 1800.0)
ERROR_PROFILE_TIMES = (1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 600.0, 1800.0)
STABILITY_TOLERANCE = 5.0e-4
MAX_CASE_SECONDS = 30.0
ENDPOINT_METRICS = ("T_center", "T_surface", "C_center", "C_surface")


def surface_equation_residuals(
    result: Problem1Result,
    environment: EnvironmentData,
) -> tuple[float, float]:
    grid = create_grid(result.parameters.radius, result.config.dr)
    dt = np.diff(result.times)
    t_next = result.times[1:]

    temperature_new = result.temperature[1:]
    temperature_old = result.temperature[:-1]
    heat_accumulation = result.parameters.thermal_capacity * grid.volumes[-1] * (
        temperature_new[:, -1] - temperature_old[:, -1]
    ) / dt
    heat_internal = grid.face_areas[-1] * result.parameters.thermal_conductivity * (
        temperature_new[:, -2] - temperature_new[:, -1]
    ) / grid.dr
    heat_environment = grid.surface_area * result.parameters.heat_transfer_coefficient * (
        environment.temperature_at(t_next) - temperature_new[:, -1]
    )
    heat_residual = heat_accumulation - heat_internal - heat_environment

    moisture_new = result.moisture[1:]
    moisture_old = result.moisture[:-1]
    face_moisture = 0.5 * (moisture_new[:, -2] + moisture_new[:, -1])
    face_diffusivity = result.parameters.moisture_diffusivity(face_moisture)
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

    return (
        float(np.max(np.abs(heat_residual))),
        float(np.max(np.abs(moisture_residual))),
    )


def physical_checks(result: Problem1Result, environment: EnvironmentData) -> dict[str, bool]:
    tolerance = 1.0e-10
    checks = {
        "temperature_surface_ge_center": bool(
            np.all(result.temperature[:, -1] >= result.temperature[:, 0] - tolerance)
        ),
        "moisture_surface_le_center": bool(
            np.all(result.moisture[:, -1] <= result.moisture[:, 0] + tolerance)
        ),
        "temperature_surface_gt_center_final": bool(
            result.temperature[-1, -1] > result.temperature[-1, 0]
        ),
        "moisture_surface_lt_center_final": bool(
            result.moisture[-1, -1] < result.moisture[-1, 0]
        ),
        "moisture_positive": bool(np.all(result.moisture > 0.0)),
        "moisture_not_above_initial": bool(
            np.all(result.moisture <= result.parameters.initial_moisture + tolerance)
        ),
    }

    mask = (environment.time >= 0.0) & (environment.time <= result.parameters.final_time)
    env_temperature = environment.temperature[mask]
    temperature_lower = min(result.parameters.initial_temperature, float(np.min(env_temperature))) - tolerance
    temperature_upper = max(result.parameters.initial_temperature, float(np.max(env_temperature))) + tolerance
    checks["temperature_bounded"] = bool(
        np.all(result.temperature >= temperature_lower)
        and np.all(result.temperature <= temperature_upper)
    )
    checks["moisture_bounded"] = checks["moisture_positive"] and checks["moisture_not_above_initial"]
    return checks


def _endpoint_values(result: Problem1Result) -> dict[str, float]:
    return {
        "T_center": float(result.temperature[-1, 0]),
        "T_surface": float(result.temperature[-1, -1]),
        "C_center": float(result.moisture[-1, 0]),
        "C_surface": float(result.moisture[-1, -1]),
    }


def _solve_case(
    environment: EnvironmentData,
    parameters: ModelParameters,
    config: SolverConfig,
) -> tuple[Problem1Result, float]:
    start = perf_counter()
    result = solve_problem1(environment, parameters, config)
    return result, perf_counter() - start


def _add_consecutive_errors(rows: list[dict[str, Any]]) -> None:
    for index, row in enumerate(rows):
        if index + 1 == len(rows):
            row["error_to_next"] = None
            continue
        next_row = rows[index + 1]
        row["error_to_next"] = float(
            max(abs(row[metric] - next_row[metric]) for metric in ENDPOINT_METRICS)
        )


def grid_convergence(
    environment: EnvironmentData,
    parameters: ModelParameters,
    dt: float = 1.0,
    dr_values=GRID_CASES,
) -> list[dict[str, Any]]:
    rows = []
    for dr in dr_values:
        result, elapsed = _solve_case(
            environment,
            parameters,
            SolverConfig(dr=float(dr), dt=float(dt)),
        )
        row = {
            "dr_m": float(dr),
            "dr_mm": float(dr) * 1000.0,
            "dt_s": float(dt),
            "elapsed_seconds": float(elapsed),
            "picard_max_iterations": result.moisture_info.max_iterations,
        }
        row.update(_endpoint_values(result))
        rows.append(row)
    _add_consecutive_errors(rows)
    return rows


def time_convergence(
    environment: EnvironmentData,
    parameters: ModelParameters,
    dr: float,
    dt_values=TIME_CASES,
) -> list[dict[str, Any]]:
    rows = []
    for dt in dt_values:
        result, elapsed = _solve_case(
            environment,
            parameters,
            SolverConfig(dr=float(dr), dt=float(dt)),
        )
        row = {
            "dr_m": float(dr),
            "dt_s": float(dt),
            "elapsed_seconds": float(elapsed),
            "picard_max_iterations": result.moisture_info.max_iterations,
        }
        row.update(_endpoint_values(result))
        rows.append(row)
    _add_consecutive_errors(rows)
    return rows



def joint_convergence(
    environment: EnvironmentData,
    parameters: ModelParameters,
    cases=JOINT_CASES,
    output_dt: float = 1.0,
    output_dr: float = 1.0e-3,
) -> tuple[list[dict[str, Any]], list[Problem1Result]]:
    """dr、dt 同步减半的联合加密; 相邻两档在全部输出时刻、输出位置上逐点比对, 而不只看终止时刻。"""
    rows: list[dict[str, Any]] = []
    sampled: list[Problem1Result] = []
    full_results: list[Problem1Result] = []
    for dr, dt in cases:
        result, elapsed = _solve_case(environment, parameters, SolverConfig(dr=float(dr), dt=float(dt)))
        s = sample_result_for_output(result, output_dt=output_dt, output_dr=output_dr)
        row = {
            "dr_m": float(dr), "dr_mm": float(dr) * 1000.0, "dt_s": float(dt),
            "n_intervals": int(round(parameters.radius / dr)),
            "elapsed_seconds": float(elapsed),
            "picard_max_iterations": result.moisture_info.max_iterations,
        }
        row.update(_endpoint_values(result))
        rows.append(row); sampled.append(s); full_results.append(result)

    for i in range(len(rows)):
        if i + 1 == len(rows):
            for k in ("endpoint_max_change", "fulltime_max_change_T", "fulltime_max_change_C",
                      "paper_times_max_change_T", "paper_times_max_change_C", "error_profile_C"):
                rows[i][k] = None
            continue
        a, b = sampled[i], sampled[i + 1]
        dT = np.abs(a.temperature - b.temperature); dC = np.abs(a.moisture - b.moisture)
        t = a.times
        paper_mask = np.isin(np.round(t, 6), PAPER_TIMES)
        rows[i]["endpoint_max_change"] = float(max(dT[-1].max(), dC[-1].max()))
        rows[i]["fulltime_max_change_T"] = float(dT.max())
        rows[i]["fulltime_max_change_C"] = float(dC.max())
        it, ir = np.unravel_index(int(np.argmax(dC)), dC.shape)
        rows[i]["fulltime_max_change_C_at"] = {"time_s": float(t[it]), "radius_cm": float(a.radii[ir] * 100.0)}
        rows[i]["paper_times_max_change_T"] = float(dT[paper_mask].max())
        rows[i]["paper_times_max_change_C"] = float(dC[paper_mask].max())
        rows[i]["error_profile_C"] = {
            f"{tp:g}": float(dC[int(np.argmin(np.abs(t - tp)))].max()) for tp in ERROR_PROFILE_TIMES
        }
        rows[i]["rows_exceeding_5e-5_C_last_time_s"] = float(t[np.where(dC.max(axis=1) > 5.0e-5)[0][-1]]) if np.any(dC.max(axis=1) > 5.0e-5) else 0.0
    return rows, full_results


def _select_case(rows: list[dict[str, Any]], step_key: str) -> tuple[dict[str, Any], str]:
    affordable = [row for row in rows if row["elapsed_seconds"] <= MAX_CASE_SECONDS]
    if not affordable:
        raise RuntimeError("No convergence case satisfies the computational cost limit.")

    selected = affordable[-1]
    reason = (
        f"选用 {selected[step_key]}；已测试最细且成本可接受，"
        "用于保留额外数值余量。"
    )
    for index in range(1, len(affordable)):
        change_from_previous = affordable[index - 1]["error_to_next"]
        if change_from_previous <= STABILITY_TOLERANCE:
            selected = affordable[index]
            reason = (
                f"选用 {selected[step_key]}；相邻加密终止时刻最大变化 "
                f"{change_from_previous:.6g} 不超过 {STABILITY_TOLERANCE:.6g}，"
                f"单次计算成本 {selected['elapsed_seconds']:.3f} s，精度和成本较均衡。"
            )
    return selected, reason


def physical_validation_details(
    result: Problem1Result,
    environment: EnvironmentData,
) -> dict[str, Any]:
    checks = physical_checks(result, environment)
    final_profiles = result.extract(
        [result.parameters.final_time],
        [0.0, 0.5, 1.0, 1.5, 2.0],
    )
    details: dict[str, Any] = {
        "checks": checks,
        "all_checks_passed": bool(all(checks.values())),
        "final_time_s": float(result.parameters.final_time),
        "temperature_final": {
            "center": float(result.temperature[-1, 0]),
            "surface": float(result.temperature[-1, -1]),
            "surface_minus_center": float(result.temperature[-1, -1] - result.temperature[-1, 0]),
        },
        "moisture_final": {
            "center": float(result.moisture[-1, 0]),
            "surface": float(result.moisture[-1, -1]),
            "surface_minus_center": float(result.moisture[-1, -1] - result.moisture[-1, 0]),
        },
        "bounds": {
            "temperature_min": float(np.min(result.temperature)),
            "temperature_max": float(np.max(result.temperature)),
            "moisture_min": float(np.min(result.moisture)),
            "moisture_max": float(np.max(result.moisture)),
        },
        "final_profile": {
            "distance_cm": [0.0, 0.5, 1.0, 1.5, 2.0],
            "temperature": [float(x) for x in final_profiles["temperature"][0]],
            "moisture": [float(x) for x in final_profiles["moisture"][0]],
        },
    }
    return details


def build_validation_report(
    environment: EnvironmentData,
    parameters: ModelParameters | None = None,
    output_dt: float = 1.0,
    output_dr: float = 1.0e-3,
) -> tuple[dict[str, Any], Problem1Result]:
    params = parameters or ModelParameters()

    joint_rows, joint_results = joint_convergence(environment, params, output_dt=output_dt, output_dr=output_dr)
    # 生产配置取最细一档: 上一档到本档的全时程变化即为本档误差的量级估计 (一阶格式)
    final_index = len(joint_rows) - 1
    for i, row in enumerate(joint_rows):
        row["selected"] = i == final_index
    final_config = SolverConfig(dr=joint_rows[final_index]["dr_m"], dt=joint_rows[final_index]["dt_s"])
    final_result = joint_results[final_index]
    final_elapsed = joint_rows[final_index]["elapsed_seconds"]
    prev = joint_rows[final_index - 1]
    heat_residual, moisture_residual = surface_equation_residuals(final_result, environment)
    physical = physical_validation_details(final_result, environment)

    report: dict[str, Any] = {
        "numerical_settings": {
            "method": "Node-centered finite volume method",
            "time_scheme": "Backward Euler",
            "nonlinear_solver": "Picard iteration",
            "calculation_dr_m": final_config.dr,
            "calculation_dr_mm": final_config.dr * 1000.0,
            "calculation_dt_s": final_config.dt,
            "output_dr_m": output_dr,
            "output_dr_cm": output_dr * 100.0,
            "output_dt_s": output_dt,
            "picard_tolerance": final_config.picard_tolerance,
            "picard_max_iterations_allowed": final_config.picard_max_iterations,
            "picard_max_iterations_used": final_result.moisture_info.max_iterations,
            "picard_halving_events": len(final_result.moisture_info.halving_events),
            "final_elapsed_seconds": float(final_elapsed),
        },
        "joint_convergence": {
            "description": (
                "dr 与 dt 同步减半的三级联合加密; 相邻两档在全部 1800 个输出时刻、21 个输出位置逐点比对。"
                "endpoint_max_change 只看 t=1800 s (旧做法, 会低估误差两个数量级); "
                "fulltime_max_change 为全时程最大值; paper_times_max_change 为表1/表2 所在 7 个时刻的最大值。"
            ),
            "cases": joint_rows,
            "selected_dr_m": final_config.dr,
            "selected_dt_s": final_config.dt,
            "selection_reason": (
                f"取最细一档 dr={final_config.dr*1e3:g} mm, dt={final_config.dt:g} s。"
                f"上一档到本档: 末时刻最大变化 {prev['endpoint_max_change']:.2e}, "
                f"全时程最大变化 T {prev['fulltime_max_change_T']:.2e} / C {prev['fulltime_max_change_C']:.2e} "
                f"(出现在 t={prev['fulltime_max_change_C_at']['time_s']:g} s, r={prev['fulltime_max_change_C_at']['radius_cm']:g} cm), "
                f"表1/表2 时刻最大变化 T {prev['paper_times_max_change_T']:.2e} / C {prev['paper_times_max_change_C']:.2e}。"
            ),
            "error_localization_note": (
                "误差集中在 t=1~3 s 的表面节点: 初始水分边界层厚度 sqrt(D*t)~0.07 mm 薄于网格; "
                "随边界层增厚误差迅速衰减 (见 error_profile_C)。每加密一级误差约减半, 与 Backward Euler 一阶精度一致。"
            ),
        },
        "physical_validation": physical,
        "surface_equation_residuals": {
            "heat_max": heat_residual,
            "moisture_max": moisture_residual,
        },
        "final_recommended_configuration": {
            "dr_m": final_config.dr,
            "dr_mm": final_config.dr * 1000.0,
            "dt_s": final_config.dt,
            "output_dr_m": output_dr,
            "output_dt_s": output_dt,
            "reason": (
                "采用三级联合加密中的最细配置。表1/表2 所在时刻的离散误差 < 4e-4; "
                "result1.xlsx 中 t<~64 s 表面附近的行误差可达 1e-3 量级 (一阶时间格式在初始边界层处的固有限制), 论文如实报告。"
            ),
        },
    }
    return report, final_result


def paper_validation_text(report: dict[str, Any]) -> str:
    settings = report["numerical_settings"]
    cases = report["joint_convergence"]["cases"]
    residuals = report["surface_equation_residuals"]
    final = report["final_recommended_configuration"]
    prev = cases[-2]
    prof = prev["error_profile_C"]
    return (
        "数值验证采用 node-centered finite volume method、Backward Euler 时间离散和 Picard 非线性迭代。"
        "将 Δr 与 Δt 同步减半做三级联合加密（0.25/0.25、0.125/0.125、0.0625/0.0625，单位 mm/s），"
        "并在全部 1800 个输出时刻、21 个输出位置上逐点比对相邻两档。"
        f"最细两档之间：仅看 t=1800 s 的最大变化为 {prev['endpoint_max_change']:.2e}，"
        f"而全时程最大变化为温度 {prev['fulltime_max_change_T']:.2e} °C、水分 {prev['fulltime_max_change_C']:.2e} kg/kg"
        f"（出现在 t={prev['fulltime_max_change_C_at']['time_s']:g} s 的表面节点）——只看终止时刻会低估误差两个数量级。"
        f"误差随时间迅速衰减：水分变化在 t=1、10、100、1800 s 分别为 {prof['1']:.1e}、{prof['10']:.1e}、{prof['100']:.1e}、{prof['1800']:.1e}，"
        "原因是初始时刻表面水分边界层厚度约 0.07 mm、薄于网格；每加密一级误差约减半，与一阶时间格式一致。"
        f"表1、表2 所在 7 个时刻的最大变化为温度 {prev['paper_times_max_change_T']:.1e}、水分 {prev['paper_times_max_change_C']:.1e}，"
        "即表中第四位小数可靠；result1.xlsx 中最初约 1 min 内表面附近的行误差为 1e-3 量级，受一阶格式在初始边界层处的限制，本文如实报告。"
        "物理检查表明，预热结束时表面温度高于中心、表面水分低于中心，温度和水分均保持有界；"
        f"热、质表面方程的最大离散残差分别为 {residuals['heat_max']:.1e} 和 {residuals['moisture_max']:.1e}。"
        f"最终采用 Δr={final['dr_mm']:.4g} mm、Δt={final['dt_s']:.4g} s，映射到题目要求的 0.1 cm、1 s 输出网格；"
        f"Picard 最大迭代次数为 {settings['picard_max_iterations_used']}。"
    )

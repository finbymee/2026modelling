import csv
from pathlib import Path

import numpy as np
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from q3_solver import SolverResult


def write_result3_xlsx(result: SolverResult, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    workbook = Workbook()
    worksheet = workbook.active
    worksheet.title = "Sheet1"  # 与题目模板 result3.xlsx 一致
    worksheet.cell(1, 1, "时间\\到药材中心的距离")
    for column, radius in enumerate(result.radii, start=2):
        worksheet.cell(1, column, round(float(radius * 100.0), 4))
    # 模板: 从 t=60 s 开始、只含 60 s 整数倍; 不含 t=0 行, 也不含非整数倍的烘干结束态行(结束态只在论文表5中给出)
    row = 2
    for time_value, moisture_row in zip(result.times, result.moisture):
        t = float(time_value)
        if t <= 0.0 or abs(t / 60.0 - round(t / 60.0)) > 1e-9:
            continue
        worksheet.cell(row, 1, int(round(t)))
        for column, value in enumerate(moisture_row, start=2):
            worksheet.cell(row, column, round(float(value), 4))
        row += 1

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
    workbook.save(path)
    workbook.close()
    return path


def write_paper_table5(result: SolverResult, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(["time_h", "r_0_cm", "r_0.5_cm", "r_1.0_cm", "r_1.5_cm", "r_2.0_cm"])
        for time_value, row in zip(result.paper_times, result.paper_moisture):
            if time_value == result.drying_time:
                label = "drying end"
            else:
                label = f"{time_value / 3600.0:.4f}"
            writer.writerow([label, *[f"{value:.4f}" for value in row]])
    return path


def write_numerical_summary(report: dict, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    production = report["production_configuration"]
    drying = report["drying_time"]
    threshold = report["final_threshold_check"]
    lines = [
        "Q3 Numerical Summary",
        "====================",
        f"N: {production['N']}",
        f"dr: {production['dr_mm']:.8f} mm",
        f"Early dt: {production['early_dt_s']} s until {production['early_end_s']} s",
        f"Late dt: {production['late_dt_s']} s",
        f"Scheme: {production['scheme']}",
        f"Drying time: {drying['seconds']:.6f} s = {drying['hours']:.8f} h",
        f"M(previous bracket endpoint): {threshold['previous_bracket_max_moisture']:.10f}",
        f"M(final): {threshold['final_max_moisture']:.10f}",
        f"Threshold satisfied: {threshold['final_below_threshold']}",
        f"Critical radius: {drying['final_critical_radius_m']}",
        f"Picard max iterations: {report['picard_statistics']['max_iterations']}",
        f"Halving events: {report['picard_statistics']['halving_event_count']}",
        f"Failed attempts: {report['picard_statistics']['failed_attempts']}",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path

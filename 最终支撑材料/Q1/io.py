from pathlib import Path

import numpy as np
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from .solver import Problem1Result, sample_result_for_output


def write_result_xlsx(
    result: Problem1Result,
    output_path: str | Path,
    include_initial: bool = True,
    output_dt: float | None = None,
    output_dr: float | None = None,
) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if output_dt is not None or output_dr is not None:
        result = sample_result_for_output(
            result,
            output_dt=output_dt or result.config.dt,
            output_dr=output_dr or result.config.dr,
        )

    workbook = Workbook()

    temperature_sheet = workbook.active
    temperature_sheet.title = "温度"
    moisture_sheet = workbook.create_sheet("水分浓度")

    start = 0 if include_initial else 1
    _write_matrix_sheet(
        temperature_sheet,
        result.times[start:],
        result.distances_cm,
        result.temperature[start:],
    )
    _write_matrix_sheet(
        moisture_sheet,
        result.times[start:],
        result.distances_cm,
        result.moisture[start:],
    )


    workbook.save(output_path)
    return output_path


def _write_matrix_sheet(worksheet, times: np.ndarray, distances_cm: np.ndarray, values: np.ndarray) -> None:
    worksheet.cell(row=1, column=1, value="时间\\到药材中心的距离")
    for column, distance in enumerate(distances_cm, start=2):
        worksheet.cell(row=1, column=column, value=round(float(distance), 4))

    for row, time_value in enumerate(times, start=2):
        worksheet.cell(row=row, column=1, value=int(round(float(time_value))))
        for column, value in enumerate(values[row - 2], start=2):
            worksheet.cell(row=row, column=column, value=round(float(value), 4))

    header_fill = PatternFill(fill_type="solid", fgColor="D9EAF7")
    for cell in worksheet[1]:
        cell.font = Font(bold=True)
        cell.fill = header_fill
        cell.alignment = Alignment(horizontal="center")

    for row in worksheet.iter_rows(min_row=2, min_col=2):
        for cell in row:
            cell.number_format = "0.0000"

    worksheet.column_dimensions["A"].width = 18
    for column in range(2, worksheet.max_column + 1):
        worksheet.column_dimensions[get_column_letter(column)].width = 12
    worksheet.freeze_panes = "B2"


def summary_arrays(
    result: Problem1Result,
    requested_times=(100, 300, 600, 900, 1200, 1500, 1800),
    requested_distances_cm=(0, 0.5, 1.0, 1.5, 2.0),
) -> dict[str, np.ndarray]:
    return result.extract(requested_times, requested_distances_cm)

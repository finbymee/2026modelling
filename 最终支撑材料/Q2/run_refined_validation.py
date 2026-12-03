import json
from pathlib import Path

from config import ModelParameters, ProjectPaths, SolverConfig
from environment import EnvironmentData
from output_writer import write_result_xlsx
from validation import run_validation


def main() -> None:
    paths = ProjectPaths()
    environment = EnvironmentData.from_excel(paths.data_file)
    report, result = run_validation(
        environment,
        ModelParameters(),
        production_config=SolverConfig(),
        verbose=True,
        paper_difference_path=paths.output_dir / "paper_table_difference.csv",
    )

    result_path = write_result_xlsx(
        result,
        paths.output_dir / "result2_refined.xlsx",
        output_dt=result.config.output_dt,
        output_dr=result.config.output_dr,
    )
    report_path = paths.output_dir / "validation_report_refined.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    summary_path = paths.output_dir / "numerical_summary_refined.txt"
    summary_path.write_text(
        "\n".join([
            "Q2 Refined Numerical Validation Summary",
            "========================================",
            f"Production dr: {report['final_production_grid']['dr_mm']:.6g} mm",
            f"Production dt: {report['final_time_step']:.6g} s",
            f"Reference dr: {report['reference_grid']['dr_mm']:.6g} mm",
            f"Reference dt: {report['reference_time_step']:.6g} s",
            f"Strict full-time convergence passed: {report['strict_full_time_convergence_passed']}",
            f"Paper-window convergence passed: {report['paper_window_convergence_passed']}",
            f"Spatial strict E_T: {report['strict_full_time_error']['spatial_temperature']['error']:.8e}",
            f"Spatial strict E_C: {report['strict_full_time_error']['spatial_moisture']['error']:.8e}",
            f"Temporal strict E_T: {report['strict_full_time_error']['temporal_temperature']['error']:.8e}",
            f"Temporal strict E_C: {report['strict_full_time_error']['temporal_moisture']['error']:.8e}",
            "",
            report["selection_reason"],
            "",
        ]),
        encoding="utf-8",
    )

    print(f"result2_refined.xlsx: {result_path}")
    print(f"validation_report_refined.json: {report_path}")
    print(f"numerical_summary_refined.txt: {summary_path}")
    print(f"Strict full-time convergence passed: {report['strict_full_time_convergence_passed']}")
    print(f"Paper-window convergence passed: {report['paper_window_convergence_passed']}")


if __name__ == "__main__":
    main()

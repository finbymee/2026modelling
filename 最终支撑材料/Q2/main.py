import argparse
import json
from pathlib import Path

from config import ModelParameters, ProjectPaths, SolverConfig
from coupled_solver import solve_coupled
from diagnostics import (
    material_diagnostics,
    physical_checks,
    picard_statistics,
    surface_residuals,
)
from environment import EnvironmentData
from output_writer import (
    make_figures,
    write_numerical_summary,
    write_paper_tables_csv,
    write_result_xlsx,
)
from validation import representative_metrics, run_validation


def main() -> None:
    paths = ProjectPaths()
    parser = argparse.ArgumentParser(description="Independent Q2 solver for CUMCM 2026 Problem A.")
    parser.add_argument("--data", type=Path, default=paths.data_file)
    parser.add_argument("--output", type=Path, default=paths.result_file)
    parser.add_argument("--report", type=Path, default=paths.validation_report_file)
    parser.add_argument("--summary", type=Path, default=paths.numerical_summary_file)
    parser.add_argument("--paper-tables", type=Path, default=paths.paper_tables_file)
    parser.add_argument("--paper-difference", type=Path, default=paths.output_dir / "paper_table_difference.csv")
    parser.add_argument("--figures-dir", type=Path, default=paths.figures_dir)

    parser.add_argument("--dr", type=float, default=SolverConfig.dr)
    parser.add_argument("--dt", type=float, default=SolverConfig.dt)
    parser.add_argument("--skip-validation", action="store_true")
    parser.add_argument("--no-figures", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    verbose = not args.quiet
    paths.output_dir.mkdir(parents=True, exist_ok=True)
    args.figures_dir.mkdir(parents=True, exist_ok=True)

    parameters = ModelParameters()
    environment = EnvironmentData.from_excel(args.data)
    environment.validate_coverage(0.0, parameters.final_time)

    if args.skip_validation:
        config = SolverConfig(dr=args.dr, dt=args.dt)
        result = solve_coupled(environment, parameters, config, verbose=verbose)
        report = {
            "numerical_settings": {
                "method": "Node-centered finite volume method",
                "time_scheme": "Backward Euler",
                "nonlinear_solver": "Jacobi-type Picard iteration",
                "calculation_dr_m": config.dr,
                "calculation_dr_mm": config.dr * 1000.0,
                "calculation_dt_s": config.dt,
                "output_dr_m": config.output_dr,
                "output_dt_s": config.output_dt,
                "picard_tolerance_temperature_K": config.picard_tolerance_temperature,
                "picard_tolerance_moisture": config.picard_tolerance_moisture,
                "result_shape_full": list(result.temperature.shape),
            },
            "physical_checks": physical_checks(result, environment),
            "material_property_ranges": material_diagnostics(result),
            "surface_residuals": surface_residuals(result, environment),
            "picard_statistics": picard_statistics(result.picard_info, result.times),
            "runtime_statistics": {"final_result_elapsed_seconds": result.elapsed_seconds},
            "final_recommended_configuration": {
                "dr_m": config.dr,
                "dr_mm": config.dr * 1000.0,
                "dt_s": config.dt,
                "reason": "Manual configuration; validation skipped.",
            },
            "final_representative_metrics": representative_metrics(result),
        }
    else:
        report, result = run_validation(
            environment,
            parameters,
            production_config=SolverConfig(dr=args.dr, dt=args.dt),
            verbose=verbose,
            paper_difference_path=args.paper_difference,
        )

    output_path = write_result_xlsx(
        result,
        args.output,
        output_dt=result.config.output_dt,
        output_dr=result.config.output_dr,
    )

    paper_tables_path = write_paper_tables_csv(result, args.paper_tables)
    summary_path = write_numerical_summary(report, args.summary)
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    figure_paths = []
    if not args.no_figures:
        figure_paths = make_figures(result, args.figures_dir)

    print("Q2 simulation completed.")
    print(f"result2.xlsx: {output_path}")
    print(f"paper_tables.csv: {paper_tables_path}")
    print(f"validation_report.json: {report_path}")
    print(f"numerical_summary.txt: {summary_path}")
    print(f"figures: {len(figure_paths)} files in {args.figures_dir}")
    print("Final representative metrics:")
    for item in report["final_representative_metrics"]:
        print(item)
    print("Picard statistics:")
    print(report["picard_statistics"])
    print("Material property ranges:")
    print(report["material_property_ranges"])
    print("Physical checks:")
    print(report["physical_checks"])


if __name__ == "__main__":
    main()

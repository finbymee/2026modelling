import argparse
import json
from pathlib import Path

from problem1 import EnvironmentData, ModelParameters, SolverConfig, solve_problem1
from problem1.io import summary_arrays, write_result_xlsx
from problem1.validation import build_validation_report, paper_validation_text


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Solve and validate CUMCM 2026 Problem A-1.")
    parser.add_argument("--attachment", type=Path, default=base_dir / "附件" / "附件1.xlsx")
    parser.add_argument("--output", type=Path, default=base_dir / "result1.xlsx")
    parser.add_argument("--validation-report", type=Path, default=base_dir / "validation_report.json")
    parser.add_argument("--validation-text", type=Path, default=base_dir / "Q1_Numerical_Validation.md")
    parser.add_argument("--dr", type=float, default=2.5e-4, help="Manual spatial step used with --skip-validation.")
    parser.add_argument("--dt", type=float, default=0.25, help="Manual time step used with --skip-validation.")
    parser.add_argument("--skip-validation", action="store_true")
    args = parser.parse_args()

    parameters = ModelParameters()
    environment = EnvironmentData.from_excel(args.attachment)

    if args.skip_validation:
        result = solve_problem1(
            environment,
            parameters,
            SolverConfig(dr=args.dr, dt=args.dt),
        )
        report = None
    else:
        report, result = build_validation_report(environment, parameters)

    output_path = write_result_xlsx(
        result,
        args.output,
        include_initial=False,
        output_dt=1.0,
        output_dr=1.0e-3,
    )

    print(f"Result written: {output_path}")
    print(f"Calculation grid: dr={result.config.dr:.8g} m, dt={result.config.dt:.8g} s")
    print(f"Full temperature matrix: {result.temperature.shape}")
    print(f"Full moisture matrix: {result.moisture.shape}")
    print(f"Picard max iterations: {result.moisture_info.max_iterations}")
    print(f"Picard time-step halving events: {len(result.moisture_info.halving_events)}")

    summaries = summary_arrays(result)
    print("Temperature summary at required points:")
    print(summaries["temperature"])
    print("Moisture summary at required points:")
    print(summaries["moisture"])

    if report is not None:
        args.validation_report.write_text(
            json.dumps(report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        validation_text = paper_validation_text(report)
        args.validation_text.write_text(
            "# Q1 Numerical Validation\n\n" + validation_text + "\n",
            encoding="utf-8",
        )
        print(f"Validation report written: {args.validation_report}")
        print(f"Paper validation text written: {args.validation_text}")
        print(validation_text)


if __name__ == "__main__":
    main()

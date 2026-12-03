import argparse
import json
from dataclasses import replace
from pathlib import Path

from config import ModelParameters, ProjectPaths, SolverConfig
from environment import EnvironmentData
from q3_study import _summary_case, save_checkpoint
from validation import solve_case


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one Q3 validation stage with checkpoints.")
    parser.add_argument("--stage", required=True, choices=["production", "grid", "time", "be", "env"])
    parser.add_argument("--cases", default="")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    paths = ProjectPaths()
    checkpoint_dir = paths.output_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    parameters = ModelParameters()
    config = SolverConfig()
    environment = EnvironmentData.from_excel(paths.data_file)
    verbose = not args.quiet
    stage_report = {"stage": args.stage, "cases": []}

    if args.stage == "production":
        result = solve_case(environment, parameters, config, "bdf2", "production", verbose)
        save_checkpoint(result, checkpoint_dir / "production.pkl")
        stage_report["cases"].append(_summary_case(result))

    elif args.stage == "grid":
        cases = [int(x) for x in args.cases.split(",") if x]
        for n in cases:
            result = solve_case(
                environment,
                parameters,
                replace(config, n_intervals=n),
                "bdf2",
                f"grid N={n}",
                verbose,
            )
            save_checkpoint(result, checkpoint_dir / f"grid_N{n}.pkl")
            stage_report["cases"].append(_summary_case(result))

    elif args.stage == "time":
        cases = [float(x) for x in args.cases.split(",") if x]
        for dt in cases:
            result = solve_case(
                environment,
                parameters,
                replace(config, late_dt=dt),
                "bdf2",
                f"time dt_late={dt:g}",
                verbose,
            )
            save_checkpoint(result, checkpoint_dir / f"time_dt{dt:g}.pkl")
            stage_report["cases"].append(_summary_case(result))

    elif args.stage == "be":
        cases = [float(x) for x in args.cases.split(",") if x]
        for dt in cases:
            result = solve_case(
                environment,
                parameters,
                replace(config, late_dt=dt),
                "be",
                f"BE dt_late={dt:g}",
                verbose,
            )
            save_checkpoint(result, checkpoint_dir / f"be_dt{dt:g}.pkl")
            stage_report["cases"].append(_summary_case(result))

    elif args.stage == "env":
        if not args.cases:
            raise ValueError("env stage requires --cases")
        tail_start = max(0.0, environment.attachment_end_time - 3600.0)
        tail_t, tail_c = environment.tail_average(tail_start)
        definitions = {
            "tail": ("attachment_tail_average", tail_t, tail_c, 0.0),
            "T49": ("T_minus_1C", 49.0, 0.05, 0.0),
            "T51": ("T_plus_1C", 51.0, 0.05, 0.0),
            "C045": ("C_minus_0.005", 50.0, 0.045, 0.0),
            "C055": ("C_plus_0.005", 50.0, 0.055, 0.0),
            "smooth": ("smooth_transition_300s", 50.0, 0.05, 300.0),
        }
        for key in args.cases.split(","):
            label, temperature, moisture, transition = definitions[key]
            env = EnvironmentData.from_excel(
                paths.data_file,
                long_temperature_celsius=temperature,
                long_moisture=moisture,
                transition_width=transition,
            )
            result = solve_case(env, parameters, config, "bdf2", f"environment {label}", verbose)
            save_checkpoint(result, checkpoint_dir / f"env_{key}.pkl")
            stage_report["cases"].append({
                **_summary_case(result),
                "case": label,
                "long_T_C": temperature,
                "long_C": moisture,
                "transition_width_s": transition,
            })

    report_path = checkpoint_dir / f"{args.stage}_{args.cases.replace(',', '_') or 'all'}.json"
    report_path.write_text(json.dumps(stage_report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"stage report: {report_path}")


if __name__ == "__main__":
    main()

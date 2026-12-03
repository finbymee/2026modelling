from pathlib import Path

from config import ProjectPaths
from environment import EnvironmentData
from q3_study import (
    _material_diagnostics,

    _old_result_comparison,
    _summary_case,
    load_checkpoint,
    write_all_outputs,
)
from validation import (
    compare_output_fields,
    observed_spatial_order,
    production_summary,
    richardson_estimate,
)

GRID_CASES = (100, 200, 400, 800, 1600, 3200)
TIME_CASES = (1.0, 2.0, 5.0, 10.0, 30.0, 60.0)
BE_CASES = (1.0, 5.0, 30.0)
ENV_CASES = ("tail", "T49", "T51", "C045", "C055", "smooth")


def main() -> None:
    paths = ProjectPaths()
    checkpoint_dir = paths.output_dir / "checkpoints"
    production = load_checkpoint(checkpoint_dir / "production.pkl")

    grid_results = {n: load_checkpoint(checkpoint_dir / f"grid_N{n}.pkl") for n in GRID_CASES}
    grid_cases = []
    for n, result in grid_results.items():
        case = _summary_case(result)
        case["td_error_vs_reference_hours"] = abs(
            result.drying_time_hours - grid_results[3200].drying_time_hours
        )
        grid_cases.append(case)
    drying_times = {n: result.drying_time_hours for n, result in grid_results.items()}
    grid_report = {
        "cases": grid_cases,
        "drying_times_hours": {str(n): drying_times[n] for n in GRID_CASES},
        "reference_N": 3200,
        "production_N": 1600,
        "td_error_production_vs_reference_hours": abs(
            production.drying_time_hours - grid_results[3200].drying_time_hours
        ),
        "observed_spatial_order": observed_spatial_order(drying_times),
        "richardson": richardson_estimate(drying_times),
        "field_convergence_production_vs_reference": compare_output_fields(
            production, grid_results[3200]
        ),
    }

    time_results = {dt: load_checkpoint(checkpoint_dir / f"time_dt{dt:g}.pkl") for dt in TIME_CASES}
    time_cases = []
    for dt, result in time_results.items():
        time_cases.append({
            **_summary_case(result),
            "td_error_vs_reference_hours": abs(
                result.drying_time_hours - time_results[1.0].drying_time_hours
            ),
            "field_error_vs_reference": compare_output_fields(result, time_results[1.0]),
        })
    time_report = {
        "reference_late_dt_s": 1.0,
        "production_late_dt_s": 5.0,
        "cases": time_cases,
    }

    be_cases = []
    for dt in BE_CASES:
        bdf2 = time_results[dt]
        be = load_checkpoint(checkpoint_dir / f"be_dt{dt:g}.pkl")
        be_cases.append({
            "late_dt_s": dt,
            "bdf2": _summary_case(bdf2),
            "be": _summary_case(be),
            "td_difference_hours": abs(bdf2.drying_time_hours - be.drying_time_hours),
            "field_difference": compare_output_fields(bdf2, be),
        })
    be_report = {
        "note": "For a fixed Picard iteration, BE and BDF2 lead to tridiagonal systems of the same size and comparable linear-solve cost; BDF2 requires one additional history state.",
        "cases": be_cases,
    }

    environment = EnvironmentData.from_excel(paths.data_file)
    tail_start = max(0.0, environment.attachment_end_time - 3600.0)
    tail_t, tail_c = environment.tail_average(tail_start)
    env_meta = {
        "tail": ("attachment_tail_average", tail_t, tail_c, 0.0),
        "T49": ("T_minus_1C", 49.0, 0.05, 0.0),
        "T51": ("T_plus_1C", 51.0, 0.05, 0.0),
        "C045": ("C_minus_0.005", 50.0, 0.045, 0.0),
        "C055": ("C_plus_0.005", 50.0, 0.055, 0.0),
        "smooth": ("smooth_transition_300s", 50.0, 0.05, 300.0),
    }
    env_cases = [{
        "case": "baseline",
        "long_T_C": 50.0,
        "long_C": 0.05,
        "td_hours": production.drying_time_hours,
        "td_difference_hours": 0.0,
        "runtime_seconds": production.runtime_seconds,
    }]
    for key in ENV_CASES:
        result = load_checkpoint(checkpoint_dir / f"env_{key}.pkl")
        label, temperature, moisture, transition = env_meta[key]
        env_cases.append({
            "case": label,
            "long_T_C": temperature,
            "long_C": moisture,
            "transition_width_s": transition,
            "td_hours": result.drying_time_hours,
            "td_difference_hours": abs(result.drying_time_hours - production.drying_time_hours),
            "runtime_seconds": result.runtime_seconds,
        })
    environment_report = {
        "tail_average_start_s": tail_start,
        "tail_average_T_C": tail_t,
        "tail_average_C": tail_c,
        "note": "A ±1°C perturbation is introduced as a sensitivity scenario for the assumed long-term chamber temperature.",
        "cases": env_cases,
    }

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
    write_all_outputs(report, production)
    print(f"Drying time: {production.drying_time:.6f} s = {production.drying_time_hours:.8f} h")


if __name__ == "__main__":
    main()

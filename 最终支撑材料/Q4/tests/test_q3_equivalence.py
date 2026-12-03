# -*- coding: utf-8 -*-
"""GATE 2 — full Q3-equivalence regression (Mode A).

Runs the Q4 constant-radius xi solver (R = 0.020 m, Appendix 3, frozen Q3
production configuration) and regresses against the frozen Q3 reference data:

  * event level : t_d vs 206904.53125 s (target |Delta| <= 1 s);
  * field level : moisture field on the common 60 s x 0.1 cm output grid
                  (reference = frozen Q3 result3.xlsx, 4-decimal values);
  * Picard/physical level : iteration counts, failures, state ranges,
                  material ranges, Robin residuals.

Q4 independence: this test never imports any Q3 module; frozen Q3 outputs are
loaded only as reference data.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
Q4_ROOT = os.path.dirname(HERE)
for _p in (Q4_ROOT,):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import openpyxl  # noqa: E402

import config as q4config  # noqa: E402
import q4_solver  # noqa: E402
from audit_gate1_metrics import run_audit  # noqa: E402
from environment import EnvironmentData  # noqa: E402

TD_Q3 = q4config.Q3_REFERENCE_TD_SECONDS
FIELD_GATE_MAX_ABS = 2.0e-4      # reference is 4-decimal quantized (5e-5 floor + last-digit flips)
FIELD_GATE_MAX_BIAS = 2.5e-5
DTD_GATE_SECONDS = 1.0


def load_reference_field():
    """Frozen Q3 result3.xlsx -> (times list, radii header, {time_key: values})."""
    import openpyxl as px
    wb = px.load_workbook(q4config.Q3_RESULT_FILE, read_only=True)
    ws = wb[wb.sheetnames[0]]
    rows = list(ws.iter_rows(values_only=True))
    header = rows[0]
    radii = [float(x) for x in header[1:]]
    times = []
    table = {}
    for row in rows[1:]:
        t = float(row[0])
        times.append(t)
        table[round(t, 6)] = np.asarray(row[1:], dtype=float)
    wb.close()
    return times, radii, table


def main():
    print("=" * 78)
    print("GATE 2 - Q3-equivalence regression (constant R = 0.020 m, Appendix 3)")
    print("=" * 78)

    # ---- Gate 1 metric audit (hard gate 1) ----
    audit = run_audit(verbose=False)
    print("gate1 audit: max rel = %.3e, pass = %s" % (
        audit["recomputed_max_relative_matrix_difference"], audit["gate1_pass"]))

    # ---- run constant-radius xi solver ----
    environment = EnvironmentData.from_excel(q4config.ATTACHMENT1_FILE)
    result = q4_solver.solve(environment, verbose=True)
    info = result.picard_info

    # ---- event-level regression ----
    dtd_s = result.drying_time - TD_Q3
    dtd_h = dtd_s / 3600.0
    threshold_left = result.previous_bracket_max_moisture
    threshold_right = result.final_max_moisture
    bracket_width = result.bracket[1] - result.bracket[0]
    bracket_valid = bool(
        threshold_left >= q4config.ModelParameters.threshold_moisture
        and threshold_right < q4config.ModelParameters.threshold_moisture
    )

    # ---- field-level regression vs frozen result3.xlsx (4-decimal) ----
    ref_times, ref_radii, ref_table = load_reference_field()
    ref_time_set = set(ref_table.keys())

    max_abs = -1.0
    max_abs_time = None
    max_abs_radius = None
    signed_sum = 0.0
    abs_sum = 0.0
    count = 0
    representative = {}

    for i, t in enumerate(result.times):
        key = round(float(t), 6)
        if key not in ref_time_set:
            continue
        ref_row = ref_table[key]
        q4_row = np.round(result.moisture[i], 10)  # raw Q4 values (unrounded)
        delta = q4_row - ref_row
        signed_sum += float(np.sum(delta))
        abs_sum += float(np.sum(np.abs(delta)))
        count += delta.size
        local_max = float(np.max(np.abs(delta)))
        representative[key] = local_max
        if local_max > max_abs:
            max_abs = local_max
            j = int(np.argmax(np.abs(delta)))
            max_abs_time = float(t)
            max_abs_radius = float(ref_radii[j])

    mean_signed = signed_sum / count
    mean_abs = abs_sum / count

    representative_times_s = [600.0, 1800.0, 10800.0, 86400.0, 172800.0, 206880.0, TD_Q3]
    representative_table = {
        ("%.6f" % tt): representative.get(round(tt, 6)) for tt in representative_times_s
    }
    representative_table["1.000000"] = None  # 1 s is not on the frozen 60 s output grid

    # ---- Picard / physical regression ----
    picard_stats = {
        "nominal_steps": len(info.nominal_iterations),
        "accepted_substeps": int(sum(info.accepted_substeps)),
        "mean_iterations": float(np.mean(info.iterations_per_accepted_substep)),
        "max_iterations": int(info.max_iterations),
        "failed_attempts": int(info.failed_attempts),
        "halving_event_count": len(info.halving_events),
        "max_subdivision_depth": int(info.max_subdivision_depth),
    }
    robin_residuals = {
        "heat_max": float(info.max_heat_residual),
        "heat_max_time": info.max_heat_residual_time,
        "moisture_max": float(info.max_moisture_residual),
        "moisture_max_time": info.max_moisture_residual_time,
    }

    with open(q4config.Q3_VALIDATION_REPORT, encoding="utf-8") as fh:
        frozen = json.load(fh)
    frozen_picard = frozen["picard_statistics"]
    frozen_robin = frozen["robin_residuals"]
    frozen_state = frozen["state_validity_checks"]["state_ranges"]

    # ---- gate decision ----
    gate2_pass = bool(
        audit["gate1_pass"]
        and abs(dtd_s) <= DTD_GATE_SECONDS
        and bracket_valid
        and max_abs <= FIELD_GATE_MAX_ABS
        and abs(mean_signed) <= FIELD_GATE_MAX_BIAS
        and picard_stats["failed_attempts"] == 0
    )

    report = {
        "gate1_metric_audit": audit,
        "configuration": {
            "mode": "A (Q3-equivalence regression)",
            "radius_m": 0.020,
            "properties": "Appendix 3",
            "n_intervals": result.config.n_intervals,
            "delta_xi": 1.0 / result.config.n_intervals,
            "delta_r_mm": 0.020 / result.config.n_intervals * 1000.0,
            "early_dt_s": result.config.early_dt,
            "early_end_s": result.config.early_end,
            "late_dt_s": result.config.late_dt,
            "scheme": result.scheme,
            "picard_tolerances": [
                result.config.picard_tolerance_temperature,
                result.config.picard_tolerance_moisture,
            ],
            "environment": "attachment1 piecewise-linear; t>14400 s: 323.15 K / 0.05",
        },
        "drying_time_q3_reference": TD_Q3,
        "drying_time_xi": result.drying_time,
        "delta_td_seconds": dtd_s,
        "delta_td_hours": dtd_h,
        "max_C_field_difference": max_abs,
        "max_C_difference_time": max_abs_time,
        "max_C_difference_radius_cm": max_abs_radius,
        "field_mean_abs_difference": mean_abs,
        "field_mean_signed_difference": mean_signed,
        "field_compared_cells": count,
        "field_reference_note": "frozen Q3 result3.xlsx values are 4-decimal quantized",
        "representative_time_max_abs_C": representative_table,
        "max_T_field_difference_if_available": None,
        "max_T_note": "frozen Q3 outputs contain no temperature field reference (result3.xlsx: moisture only)",
        "threshold_left": threshold_left,
        "threshold_right": threshold_right,
        "bracket": [result.bracket[0], result.bracket[1]],
        "bracket_width_seconds": bracket_width,
        "bracket_valid_unrounded": bracket_valid,
        "critical_location": result.final_critical_location,
        "picard_statistics": picard_stats,
        "frozen_q3_picard_statistics": {
            "nominal_steps": frozen_picard["nominal_steps"],
            "mean_iterations": frozen_picard["mean_iterations"],
            "max_iterations": frozen_picard["max_iterations"],
            "failed_attempts": frozen_picard["failed_attempts"],
            "halving_event_count": frozen_picard["halving_event_count"],
        },
        "state_ranges": result.state_ranges,
        "frozen_q3_state_ranges": frozen_state,
        "material_property_ranges": result.material_property_ranges,
        "robin_residuals": robin_residuals,
        "frozen_q3_robin_residuals": frozen_robin,
        "runtime_seconds": result.runtime_seconds,
        "gate2_pass": gate2_pass,
    }

    with open(q4config.GATE2_REPORT_FILE, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False, default=str)

    lines = [
        "GATE 2 - Q3-EQUIVALENCE REGRESSION SUMMARY (Mode A: constant R, Appendix 3)",
        "=" * 76,
        "Gate 1 metric audit : max rel = %.3e (tol 1e-12) -> %s" % (
            audit["recomputed_max_relative_matrix_difference"],
            "PASS" if audit["gate1_pass"] else "FAIL",
        ),
        "drying time xi      : %.5f s (%.8f h)" % (result.drying_time, result.drying_time_hours),
        "drying time Q3 ref  : %.5f s (%.8f h)" % (TD_Q3, TD_Q3 / 3600.0),
        "delta td            : %+.6f s (%+.3e h)" % (dtd_s, dtd_h),
        "threshold bracket   : [%.6f, %.6f] width %.6f s, M_left=%.10f, M_right=%.10f, valid=%s" % (
            result.bracket[0], result.bracket[1], bracket_width,
            threshold_left, threshold_right, bracket_valid,
        ),
        "critical location   : %s m" % result.final_critical_location,
        "-" * 76,
        "field regression (common 60 s x 0.1 cm grid, ref = frozen result3.xlsx, 4-decimal):",
        "  max |dC|            : %.3e at t=%.1f s, r=%.2f cm" % (max_abs, max_abs_time, max_abs_radius),
        "  mean |dC|           : %.3e over %d cells" % (mean_abs, count),
        "  mean signed dC      : %+.3e (bias check)" % mean_signed,
        "  representative max|dC| by time (s): " + ", ".join(
            "%s:%s" % (k, ("%.2e" % v) if v is not None else "n/a")
            for k, v in representative_table.items()
        ),
        "  max |dT|            : n/a (no frozen temperature field reference)",
        "-" * 76,
        "Picard: mean %.4f / max %d / failed %d / halvings %d / nominal steps %d" % (
            picard_stats["mean_iterations"], picard_stats["max_iterations"],
            picard_stats["failed_attempts"], picard_stats["halving_event_count"],
            picard_stats["nominal_steps"],
        ),
        "frozen Q3: mean %.4f / max %d / failed %d / halvings %d / nominal steps %d" % (
            frozen_picard["mean_iterations"], frozen_picard["max_iterations"],
            frozen_picard["failed_attempts"], frozen_picard["halving_event_count"],
            frozen_picard["nominal_steps"],
        ),
        "Robin residuals: heat %.3e (frozen %.3e), moisture %.3e (frozen %.3e)" % (
            robin_residuals["heat_max"], frozen_robin["heat_max"],
            robin_residuals["moisture_max"], frozen_robin["moisture_max"],
        ),
        "state ranges: T [%.6f, %.6f], C [%.8f, %.8f]" % (
            result.state_ranges["T_min_seen"], result.state_ranges["T_max_seen"],
            result.state_ranges["C_min_seen"], result.state_ranges["C_max_seen"],
        ),
        "=" * 76,
        "GATE 2 RESULT: " + ("PASS" if gate2_pass else "FAIL"),
        "=" * 76,
    ]
    summary = "\n".join(lines)
    with open(q4config.GATE2_SUMMARY_FILE, "w", encoding="utf-8") as fh:
        fh.write(summary + "\n")
    print(summary)

    if not gate2_pass:
        sys.exit(1)


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""Part 3: Attachment-2 / Appendix-4 consistency audit (post-processing).

IMPORTANT ASSUMPTION STATEMENT
------------------------------
This audit is CONDITIONAL on interpreting Appendix-4 rho(C) = 760 + 90 C as
the CURRENT wet-material bulk density. The problem statement does not
explicitly guarantee this interpretation.

For dry-basis moisture C = m_water / m_dry, the current dry-solid mass per
current material volume is

    g(C) = rho(C) / (1 + C).

Under the idealized assumptions (constant axial length, conserved total
dry-solid mass, radial deformation represented globally by R(t)), the dry
mass per unit axial length is proportional to

    2 R(t)^2 int_0^1 g(X(xi,t)) xi dxi,

initially R0^2 g(C0). Hence the dry-mass-consistent ideal radius benchmark

    R_ideal(t) = R0 sqrt( g(C0) / [2 int_0^1 g(X(xi,t)) xi dxi] ).

The FORMAL measured-radius Case D solution X(xi,t) is used for this
post-processing audit. This is NOT a second coupled PDE solution; it is a
consistency benchmark. The 2 int g(X) xi dxi integral is evaluated with the
same FVM control-volume weights used by the solver (sum (V_i/pi) g(X_i)).

Outputs: q4_radius_consistency.csv and q4_radius_consistency.json.
"""
import csv
import json

import numpy as np

import config as q4config
import production_policy
import q4_study
from grid_xi import create_xi_grid
from material_properties import APPENDIX4

TABLE_HOURS = [0, 6, 12, 18, 24, 30, 36, 42, 48]
ATTACHMENT2_FINAL_RADIUS_CM = 1.198


def g_dry_per_volume(C):
    """g(C) = rho_app4(C) / (1 + C): current dry-solid mass per current volume."""
    C = np.asarray(C, dtype=float)
    return APPENDIX4.density(C) / (1.0 + C)


def main(verbose=True):
    params = q4config.ModelParameters()
    r0 = params.radius
    c0 = params.initial_moisture

    with open(q4config.Q4_ROOT / "q4_production_config.json", encoding="utf-8") as fh:
        prod = json.load(fh)["production_configuration"]
    n_prod = int(prod["N"])
    dt_prod = float(prod["late_dt_s"])

    be_restart = production_policy.be_restart_at_early_end()
    label = q4_study.make_label(
        "caseD", n_prod, dt_prod, "linear", "appendix4", "base", be_restart)
    run = q4_study.load_cache(label)
    td_s = float(run["meta"]["td_seconds"])

    xi_grid = create_xi_grid(n_prod)
    weights = xi_grid.volumes / np.pi  # 2*int f(xi) xi dxi ~= sum(weights * f_i)

    radius_data = q4_study.get_radius("linear")
    snap_times = np.asarray(run["snap_times"], dtype=float)
    snap_C = run["snap_C"]

    def moisture_at_mark(t_mark):
        if t_mark == 0.0:
            return np.full(xi_grid.n_nodes, c0)
        j = int(np.argmin(np.abs(snap_times - t_mark)))
        if abs(snap_times[j] - t_mark) > 1.0:
            raise RuntimeError(f"no Case D snapshot within 1 s of t={t_mark} s")
        return snap_C[j]

    marks_s = [h * 3600.0 for h in TABLE_HOURS] + [td_s]
    rows = []
    for t_mark in marks_s:
        X = moisture_at_mark(t_mark)
        j_int = float(np.sum(weights * g_dry_per_volume(X)))
        r_ideal = r0 * float(np.sqrt(g_dry_per_volume(c0) / j_int))
        r_obs = float(radius_data.radius_at(t_mark))
        rows.append({
            "time_h": t_mark / 3600.0,
            "time_s": float(t_mark),
            "R_obs_cm": 100.0 * r_obs,
            "R_ideal_cm": 100.0 * r_ideal,
            "Delta_R_structure_cm": 100.0 * (r_obs - r_ideal),
            "S_cons": (r_obs / r_ideal) ** 2,
            "is_drying_end": bool(abs(t_mark - td_s) < 1e-9),
        })

    r_dry_ideal = r0 * float(np.sqrt(g_dry_per_volume(c0) / g_dry_per_volume(0.0)))
    j_max = max(rows, key=lambda r: abs(r["Delta_R_structure_cm"]))
    end = rows[-1]
    s_min_row = min(rows, key=lambda r: r["S_cons"])
    s_cons_summary = {
        "S_cons_0": rows[0]["S_cons"],
        "S_cons_min": s_min_row["S_cons"],
        "S_cons_min_time_h": s_min_row["time_h"],
        "S_cons_at_drying_end": end["S_cons"],
        "note": "minimum over the audited time marks (0..48 h every 6 h + drying end)",
        "narrative": (
            "the consistency ratio equals unity by construction at t=0, falls "
            "below unity rapidly during early shrinkage, reaches its largest "
            "deviation around %.3f h (S_cons=%.6f), and partially recovers "
            "later while remaining below unity at drying completion (S_cons=%.6f)."
            % (s_min_row["time_h"], s_min_row["S_cons"], end["S_cons"])
        ),
    }

    csv_path = q4config.Q4_ROOT / "q4_radius_consistency.csv"
    fields = ["time_h", "time_s", "R_obs_cm", "R_ideal_cm",
              "Delta_R_structure_cm", "S_cons", "is_drying_end"]
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    doc = {
        "assumption_statement": (
            "This audit is CONDITIONAL on interpreting Appendix-4 rho(C)=760+90C "
            "as the current wet-material bulk density. The problem statement does "
            "not explicitly guarantee this interpretation."
        ),
        "definitions": {
            "g(C)": "rho(C)/(1+C): current dry-solid mass per current material volume",
            "R_ideal": "R0*sqrt(g(C0)/(2*int_0^1 g(X) xi dxi)); dry-mass-consistent "
                       "ideal radius benchmark under constant-length, conserved "
                       "dry-solid mass, global radial shrinkage assumptions",
            "Delta_R_structure": "R_obs - R_ideal",
            "S_cons": "R_obs^2 / R_ideal^2",
        },
        "method_note": (
            "Post-processing of the FORMAL measured-radius Case D solution "
            f"(N={n_prod}, late dt={dt_prod:g} s); NOT a second coupled PDE run. "
            "Integral evaluated with solver FVM control-volume weights."
        ),
        "table": rows,
        "s_cons_summary": s_cons_summary,
        "uniform_dry_limit": {
            "R_dry_ideal_cm": 100.0 * r_dry_ideal,
            "definition": "theoretical C=0 everywhere limit R0*sqrt(g(C0)/g(0)); "
                          "NOT the actual drying threshold C_max=0.15 state",
            "note": "theoretical limiting consistency check (hypothetical uniform "
                    "C=0 state); distinct from R_ideal(td) at the actual drying "
                    "criterion M=0.15; the two must not be mixed",
            "attachment2_final_radius_cm": ATTACHMENT2_FINAL_RADIUS_CM,
            "attachment2_final_minus_R_dry_ideal_cm":
                ATTACHMENT2_FINAL_RADIUS_CM - 100.0 * r_dry_ideal,
            "comparison": (
                "observed final contraction STRONGER than the idealized C=0 "
                "density relation predicts"
                if ATTACHMENT2_FINAL_RADIUS_CM < 100.0 * r_dry_ideal
                else "observed final contraction weaker than the idealized C=0 "
                     "density relation predicts"
            ),
        },
        "drying_end_comparison": {
            "td_h": td_s / 3600.0,
            "R_obs_td_cm": end["R_obs_cm"],
            "R_ideal_td_cm": end["R_ideal_cm"],
            "Delta_R_structure_td_cm": end["Delta_R_structure_cm"],
            "S_cons_td": end["S_cons"],
        },
        "max_abs_discrepancy": {
            "time_h": j_max["time_h"],
            "Delta_R_structure_cm": j_max["Delta_R_structure_cm"],
            "S_cons": j_max["S_cons"],
            "note": "maximum over the audited time marks (0..48 h every 6 h + drying end)",
        },
        "interpretation_guidance": {
            "S_cons_approx_1": "measured radius and density/moisture relation "
                               "globally consistent under stated assumptions",
            "S_cons_below_1": "observed contraction stronger than the simple "
                              "density-based dry-mass consistency relation predicts",
            "S_cons_above_1": "observed contraction weaker",
            "caution": (
                "Deviations may reflect tissue deformation, pore restructuring, "
                "limitations of interpreting rho(C) as bulk density, and "
                "limitations of the constant-length/global-shrinkage assumptions. "
                "They are NOT proof of pore collapse or structural damage."
            ),
        },
    }
    json_path = q4config.Q4_ROOT / "q4_radius_consistency.json"
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, indent=2, ensure_ascii=False, default=str)

    if verbose:
        print("time_h   R_obs   R_ideal   Delta    S_cons")
        for r in rows:
            print("%7.3f  %.4f  %.4f  %+.4f  %.6f%s" % (
                r["time_h"], r["R_obs_cm"], r["R_ideal_cm"],
                r["Delta_R_structure_cm"], r["S_cons"],
                "  (drying end)" if r["is_drying_end"] else ""))
        print("S_cons: t=0 -> %.6f; min %.6f at %.3f h; at drying end %.6f" % (
            s_cons_summary["S_cons_0"], s_cons_summary["S_cons_min"],
            s_cons_summary["S_cons_min_time_h"], s_cons_summary["S_cons_at_drying_end"]))
        print("R_ideal(td) = %.4f cm (actual M=0.15 state)" % end["R_ideal_cm"])
        print("R_dry,ideal = %.4f cm vs attachment-2 final %.3f cm "
              "(theoretical limiting consistency check)" % (
                  100.0 * r_dry_ideal, ATTACHMENT2_FINAL_RADIUS_CM))
        print("saved", csv_path, "and", json_path)
    return doc


if __name__ == "__main__":
    main(verbose=True)

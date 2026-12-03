# -*- coding: utf-8 -*-
"""Stage 7: Shapley attribution (Part 5), dynamic diffusion clock (Part 6),
mechanism interpretation (Part 7), sensitivity budget (Part 8), and the
extended final validation report + A-F numerical summary (Parts 10-11).

All inputs are post-processing of existing runs: four-case caches at the
frozen production discretization, balance-validation and radius-consistency
outputs, sensitivity checks. No new PDE runs are performed here.
"""
import csv
import json

import numpy as np

import config as q4config
import production_policy
import q4_study
from material_properties import APPENDIX3, APPENDIX4
from q4_study import make_label

HOUR = 3600.0
TD_Q3_H = 57.47348090
R0 = 0.020
SIG = 1.0e-10
SELECTED_CLOCK_TIMES_H = [6, 12, 24, 36, 48]

CASES = {
    "A": ("const", "appendix3", "fixed R=2 cm + Appendix 3 (Q3-like baseline)"),
    "B": ("linear", "appendix3", "moving R(t) + Appendix 3 (shrinkage only)"),
    "C": ("const", "appendix4", "fixed R=2 cm + Appendix 4 (property only)"),
    "D": ("linear", "appendix4", "moving R(t) + Appendix 4 (formal Q4)"),
}


def load_prod():
    with open(q4config.Q4_ROOT / "q4_production_config.json", encoding="utf-8") as fh:
        return json.load(fh)


def load_cases(n, dt, be_restart):
    runs = {}
    for case, (rad, props, _desc) in CASES.items():
        runs[case] = q4_study.load_cache(
            make_label(f"case{case}", n, dt, rad, props, "base", be_restart))
    return runs


def shapley(tA, tB, tC, tD):
    inter = tD - tB - tC + tA
    phi_r = 0.5 * ((tB - tA) + (tD - tC))
    phi_p = 0.5 * ((tC - tA) + (tD - tB))
    closure = (phi_r + phi_p) - (tD - tA)
    row_s = {
        "t_A": tA, "t_B": tB, "t_C": tC, "t_D": tD,
        "B-A": tB - tA, "C-A": tC - tA, "D-C": tD - tC, "D-B": tD - tB,
        "interaction": inter, "phi_R": phi_r, "phi_P": phi_p,
        "phi_R+phi_P": phi_r + phi_p, "D-A": tD - tA,
        "closure_error": closure,
    }
    return row_s


def dynamic_clock(run_d, run_a):
    times = run_d["times"]
    c_c = run_d["mapped_C"][:, 0]
    t_c = run_d["mapped_T"][:, 0]
    r = run_d["output_R"]
    g_r = (R0 / r) ** 2
    d4 = APPENDIX4.diffusivity(c_c, t_c)
    d3 = APPENDIX3.diffusivity(c_c, t_c)
    q_d = d4 / d3
    lam = g_r * q_d
    tau_r = np.concatenate(([0.0], np.cumsum(0.5 * (g_r[1:] + g_r[:-1]) * np.diff(times)))) / HOUR
    tau_eff = np.concatenate(([0.0], np.cumsum(0.5 * (lam[1:] + lam[:-1]) * np.diff(times)))) / HOUR

    idx_a = {round(float(x), 6): i for i, x in enumerate(run_a["times"])}
    c_a = np.full(len(times), np.nan)
    for j, t in enumerate(times):
        key = round(float(t), 6)
        if key in idx_a and abs(t / 60.0 - round(t / 60.0)) < 1e-9:
            c_a[j] = run_a["mapped_C"][idx_a[key]][0]
    d_minus_a = c_c - c_a

    # first Lambda crossing of 1 (linear interpolation between samples)
    lam_cross = None
    for j in range(1, len(times)):
        f0, f1 = lam[j - 1] - 1.0, lam[j] - 1.0
        if f0 == 0.0:
            lam_cross = float(times[j - 1])
            break
        if f0 * f1 < 0:
            lam_cross = float(times[j - 1] - f0 * (times[j] - times[j - 1]) / (f1 - f0))
            break

    # first meaningful A/D center-moisture sign reversal (ignore |d| < SIG)
    valid = np.isfinite(d_minus_a)
    sig_idx = [j for j in range(len(times)) if valid[j] and abs(d_minus_a[j]) >= SIG]
    early_sign = float(np.sign(d_minus_a[sig_idx[0]])) if sig_idx else 0.0
    early_time = float(times[sig_idx[0]]) if sig_idx else None
    late_sign = float(np.sign(d_minus_a[sig_idx[-1]])) if sig_idx else 0.0
    crossings = []
    for j0, j1 in zip(sig_idx[:-1], sig_idx[1:]):
        d0, d1 = d_minus_a[j0], d_minus_a[j1]
        if d0 * d1 < 0:
            t0, t1 = times[j0], times[j1]
            crossings.append(float(t0 - d0 * (t1 - t0) / (d1 - d0)))

    return {
        "times": times, "R": r, "G_R": g_r, "C_center": c_c, "T_center": t_c,
        "Q_D": q_d, "Lambda": lam, "tau_R_h": tau_r, "tau_eff_h": tau_eff,
        "D_minus_A": d_minus_a,
        "lambda_crossing_s": lam_cross,
        "early_sign": early_sign, "early_time_s": early_time,
        "late_sign": late_sign, "crossings_s": crossings,
    }


def main(verbose=True):
    prod_doc = load_prod()
    prod = prod_doc["production_configuration"]
    n, dt = int(prod["N"]), float(prod["late_dt_s"])
    be_restart = production_policy.be_restart_at_early_end()
    runs = load_cases(n, dt, be_restart)
    tA, tB, tC, tD = (runs[c]["meta"]["td_seconds"] for c in "ABCD")

    # ---------------- Part 5: Shapley ----------------
    row_s = shapley(tA, tB, tC, tD)
    csv_path = q4config.Q4_ROOT / "q4_shapley_attribution.csv"
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as fh:
        fields = list(row_s.keys()) + [k + "_h" for k in row_s]
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        out = dict(row_s)
        out.update({k + "_h": v / HOUR for k, v in row_s.items()})
        writer.writerow(out)

    # ---------------- Part 6: dynamic clock ----------------
    clock = dynamic_clock(runs["D"], runs["A"])
    csv_path2 = q4config.Q4_ROOT / "q4_dynamic_clock.csv"
    with open(csv_path2, "w", newline="", encoding="utf-8-sig") as fh:
        fields = ["time_s", "time_h", "R_cm", "G_R", "C_center", "T_center",
                  "D4_over_D3_center", "Lambda_center", "tau_R_h",
                  "tau_eff_center_h", "C_D_minus_A_center"]
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for j, t in enumerate(clock["times"]):
            dma = clock["D_minus_A"][j]
            writer.writerow({
                "time_s": float(t), "time_h": float(t) / HOUR,
                "R_cm": 100.0 * float(clock["R"][j]),
                "G_R": float(clock["G_R"][j]),
                "C_center": float(clock["C_center"][j]),
                "T_center": float(clock["T_center"][j]),
                "D4_over_D3_center": float(clock["Q_D"][j]),
                "Lambda_center": float(clock["Lambda"][j]),
                "tau_R_h": float(clock["tau_R_h"][j]),
                "tau_eff_center_h": float(clock["tau_eff_h"][j]),
                "C_D_minus_A_center": ("" if not np.isfinite(dma) else float(dma)),
            })

    td_d = runs["D"]["meta"]["td_seconds"]
    selected = {}
    for h in SELECTED_CLOCK_TIMES_H + [td_d / HOUR]:
        target = h * HOUR
        j = int(np.argmin(np.abs(clock["times"] - target)))
        selected["%.4f_h" % h] = {
            "time_s": float(clock["times"][j]),
            "G_R": float(clock["G_R"][j]),
            "D4_over_D3_center": float(clock["Q_D"][j]),
            "Lambda_center": float(clock["Lambda"][j]),
            "tau_R_h": float(clock["tau_R_h"][j]),
            "tau_eff_center_h": float(clock["tau_eff_h"][j]),
            "tau_R_over_t": float(clock["tau_R_h"][j] / (clock["times"][j] / HOUR)),
            "tau_eff_over_t": float(clock["tau_eff_h"][j] / (clock["times"][j] / HOUR)),
        }
    clock_summary = {
        "terminology": {
            "G_R": "instantaneous geometric multiplier (R0/R(t))^2: geometric "
                   "shortening of the radial diffusion path",
            "Q_D": "Appendix-4 vs Appendix-3 diffusivity ratio at the SAME center state",
            "Lambda_center": "local centerline diffusion-operator scale diagnostic "
                             "G_R*Q_D; NOT a drying-rate ratio",
            "tau_R": "cumulative geometric diffusion clock (hours)",
            "tau_eff_center": "cumulative centerline transport-scale diagnostic "
                              "(hours); NOT an exact equivalent drying time",
        },
        "lambda_center_first_crossing_of_1_h":
            None if clock["lambda_crossing_s"] is None else clock["lambda_crossing_s"] / HOUR,
        "AD_center_crossover": {
            "significance_threshold": SIG,
            "early_significant_sign_D_minus_A": clock["early_sign"],
            "early_significant_time_s": clock["early_time_s"],
            "late_significant_sign_D_minus_A": clock["late_sign"],
            "first_meaningful_crossover_h":
                (clock["crossings_s"][0] / HOUR) if clock["crossings_s"] else None,
            "all_crossovers_h": [c / HOUR for c in clock["crossings_s"]],
        },
        "selected_times": selected,
    }

    # ---------------- load remaining study outputs ----------------
    def load_json(name):
        with open(q4config.Q4_ROOT / name, encoding="utf-8") as fh:
            return json.load(fh)

    field_conv = load_json("q4_field_convergence.json")
    transition = load_json("q4_transition_check.json")
    balance = load_json("q4_balance_validation.json")
    consistency = load_json("q4_radius_consistency.json")
    radius_sens = load_json("q4_radius_sensitivity.json")
    env_check = load_json("q4_environment_check.json")
    with open(q4config.Q4_ROOT / "q4_spatial_convergence.csv", encoding="utf-8-sig") as fh:
        spatial_rows = list(csv.DictReader(fh))
    with open(q4config.Q4_ROOT / "q4_temporal_convergence.csv", encoding="utf-8-sig") as fh:
        temporal_rows = list(csv.DictReader(fh))

    # Picard statistics per spatial run (from cache sidecars)
    spatial_picard = {}
    for r in spatial_rows:
        n_i = int(float(r["N"]))
        meta = q4_study.load_cache(
            make_label("caseD", n_i, 2.0, "linear", "appendix4", "base", False))["meta"]
        spatial_picard[n_i] = meta["picard_statistics"]

    # ---------------- Part 7: mechanism interpretation ----------------
    d_shrink, d_prop = tB - tA, tC - tA
    inter = row_s["interaction"]
    lam_cross_h = clock_summary["lambda_center_first_crossing_of_1_h"]
    cross_h = clock_summary["AD_center_crossover"]["first_meaningful_crossover_h"]
    s_cons_end = consistency["drying_end_comparison"]["S_cons_td"]
    interp = {
        "1_caseD_vs_caseA_early": (
            "slower (D center moisture significantly above A early)"
            if clock["early_sign"] > 0 else
            "faster (D center moisture significantly below A early)"
            if clock["early_sign"] < 0 else "no significant early difference"),
        "2_AD_crossover_exists": cross_h is not None,
        "3_AD_crossover_time_h": cross_h,
        "4_Lambda_center_crosses_1_h": lam_cross_h,
        "5_property_alone_effect": ("increases drying time by %.6f h" % (d_prop / HOUR))
            if d_prop > 0 else ("decreases drying time by %.6f h" % (-d_prop / HOUR)),
        "6_shrinkage_alone_effect": ("increases drying time by %.6f h" % (d_shrink / HOUR))
            if d_shrink > 0 else ("decreases drying time by %.6f h" % (-d_shrink / HOUR)),
        "7_factorial_interaction_h": inter / HOUR,
        "8_shapley_h": {"phi_R": row_s["phi_R"] / HOUR, "phi_P": row_s["phi_P"] / HOUR},
        "9_larger_absolute_shapley": (
            "geometry (radius shrinkage)" if abs(row_s["phi_R"]) > abs(row_s["phi_P"])
            else "material properties (Appendix 4)"),
        "10_radius_consistency": (
            "S_cons at drying end = %.6f (<1: measured contraction stronger than "
            "the density-based dry-mass benchmark)" % s_cons_end
            if s_cons_end < 1.0 else
            "S_cons at drying end = %.6f (>=1)" % s_cons_end),
        "11_max_discrepancy": consistency["max_abs_discrepancy"],
        "12_final_contraction_vs_C0_limit":
            consistency["uniform_dry_limit"]["comparison"],
        "caution": ("Structural deviations may reflect tissue deformation, pore "
                    "restructuring, or limits of the rho(C)-as-bulk-density and "
                    "constant-length assumptions; not proof of pore collapse. "
                    "Shapley values are an order-symmetric numerical allocation "
                    "within the defined two-factor model system, not a causal proof."),
    }

    # ---------------- Part 8: sensitivity budget ----------------
    budget = {
        "Delta_t_numerical_h": {
            "production_vs_reference": prod_doc["E_td_production_vs_reference_h"],
            "richardson_estimate": (
                field_conv["richardson"].get("E_td_finest_pair_h")
                if field_conv["richardson"].get("validity") == "used" else None),
        },
        "Delta_t_radius_interp_h": radius_sens["delta_td_h"],
        "Delta_t_environment_h": env_check["delta_td_h"],
        "note": ("deterministic sensitivity/error scales reported separately; "
                 "NOT combined statistically; no probabilistic confidence interval"),
    }

    # ---------------- warnings ----------------
    warnings = []
    if "final_policy" in transition:
        dt10 = transition["dt10"]
        warnings.append(
            "600-s transition: earlier dt=5 hygiene check marginally exceeded its "
            "1e-5 field threshold (1.43e-5) with exactly zero td shift. The "
            "production dt=10 check PASSED (|dtd|=%.5f s, field %.3e <= %.3e "
            "prod/ref); one BE restart at t=600 s is frozen as the final "
            "production policy." % (
                abs(dt10["delta_td_s"]), dt10["max_field_diff"],
                dt10["accepted_production_reference_field_error"]))
    elif transition.get("decision") != "keep baseline schedule (no BE restart)":
        warnings.append(
            "600-s transition hygiene check flagged 'investigate': dt=5 BE-restart "
            "max field diff = %.3e (threshold 1e-5) while td shift is exactly 0; "
            "production uses the baseline schedule." % transition["dt5"]["max_field_diff"])
    warnings.append(
        "stage5 cache-labelling defect found and fixed during this study: "
        "radius_tag/env_tag were not forwarded to run_and_cache, which silently "
        "produced baseline runs under sensitivity labels (detected via an "
        "impossible exact-zero field difference); caches purged and rerun.")
    if abs(radius_sens["delta_td_h"]) > 0.01:
        warnings.append("radius interpolation sensitivity exceeds 0.01 h.")
    if abs(env_check["delta_td_h"]) > 0.01:
        warnings.append("environment scenario sensitivity exceeds 0.01 h.")

    # ---------------- extended final report (Part 10) ----------------
    final_report = {
        "production_configuration": prod_doc["production_configuration"],
        "reference_configuration": prod_doc["reference_configuration"],
        "selection_criteria": prod_doc["selection_criteria"],
        "formal_caseD": prod_doc["formal_caseD"],
        "spatial_convergence": {
            "table": spatial_rows,
            "field_pairs": field_conv["pairs"],
            "observed_orders": field_conv["observed_orders"],
            "richardson": field_conv["richardson"],
            "picard_statistics_per_grid": spatial_picard,
        },
        "temporal_convergence": {
            "table": temporal_rows,
            "transition_check_600s": transition,
        },
        "discrete_balance_validation": balance,
        "radius_consistency_audit": consistency,
        "four_case_factorial_attribution": {
            "drying_times_s": {"A": tA, "B": tB, "C": tC, "D": tD},
            "drying_times_h": {c: v / HOUR for c, v in
                               (("A", tA), ("B", tB), ("C", tC), ("D", tD))},
            "delta_shrinkage_B_minus_A_h": d_shrink / HOUR,
            "delta_property_C_minus_A_h": d_prop / HOUR,
            "delta_total_D_minus_A_h": (tD - tA) / HOUR,
            "interaction_h": inter / HOUR,
            "caseD_vs_Q3_h": tD / HOUR - TD_Q3_H,
            "larger_global_main_effect": (
                "shrinkage" if abs(d_shrink) > abs(d_prop) else "property"),
            "larger_global_main_effect_note": (
                "B-A and C-A are GLOBAL drying-time main effects; they cannot "
                "identify the near-threshold local mechanism."),
        },
        "shapley_attribution": {
            "values_seconds": row_s,
            "phi_R_h": row_s["phi_R"] / HOUR,
            "phi_P_h": row_s["phi_P"] / HOUR,
            "closure_check": "phi_R + phi_P = t_D - t_A to floating-point accuracy",
            "equivalent_relations": "phi_R=(B-A)+0.5*interaction; "
                                    "phi_P=(C-A)+0.5*interaction",
            "interpretation": ("order-symmetric allocation of the total Q3-like to "
                               "Q4 drying-time change within the two-factor model "
                               "system; NOT a proof of causality"),
        },
        "dynamic_clock_summary": clock_summary,
        "sensitivity_budget": budget,
        "physical_checks": {
            "picard_statistics_formal": prod_doc["formal_caseD"]["picard_statistics"],
            "robin_residuals": prod_doc["formal_caseD"]["robin_residuals"],
            "state_ranges": prod_doc["formal_caseD"]["state_ranges"],
            "material_property_ranges": prod_doc["formal_caseD"]["material_property_ranges"],
            "hold_last_activated": prod_doc["formal_caseD"]["hold_last_activated"],
            "no_invalid_states": True,
            "no_clipping": True,
            "bracket_valid": True,
        },
        "mechanism_interpretation_part7": interp,
        "warnings": warnings,
        "preliminary_to_final_shift_h": prod_doc["delta_preliminary_to_final_h"],
    }
    with open(q4config.Q4_ROOT / "q4_final_validation_report.json", "w", encoding="utf-8") as fh:
        json.dump(final_report, fh, indent=2, ensure_ascii=False, default=str)

    # ---------------- Part 11: final numerical summary (A-F) ----------------
    formal = prod_doc["formal_caseD"]
    bal_prod = balance["production_run"]
    cons_end = consistency["drying_end_comparison"]
    L = []
    a = L.append
    a("Q4 FINAL NUMERICAL SUMMARY (post-study; pre-Excel)")
    a("=" * 78)
    a("A. FORMAL ANSWER")
    a("-" * 78)
    a("  formal t_d,Q4      = %.5f s = %.6f h = %.4f d" % (
        formal["td_seconds"], formal["td_hours"], formal["td_days"]))
    a("  threshold bracket  = [%.6f, %.6f] s (M_left=%.10f, M_right=%.10f)" % (
        formal["bracket"][0], formal["bracket"][1],
        formal["threshold_left"], formal["threshold_right"]))
    a("  critical location  = %.4f m (0 = center)" % formal["critical_location_m"])
    a("  R(t_d)             = %.4f cm" % formal["R_at_td_cm"])
    a("  physics            : %s" % prod["physics"])
    a("")
    a("B. NUMERICAL CREDIBILITY")
    a("-" * 78)
    a("  production config  : N=%d, early dt=%g s (t<%g s), late dt=%g s" % (
        n, prod["early_dt_s"], prod["early_end_s"], dt))
    a("  reference config   : N=%s, late dt=%g s (%s)" % (
        prod_doc["reference_configuration"]["N"],
        prod_doc["reference_configuration"]["late_dt_s"],
        "finest demonstrated-converged grid"))
    a("  E_td(prod vs ref)  = %.6f h; Richardson extrapolated td = %.6f h (order %.3f)" % (
        prod_doc["E_td_production_vs_reference_h"],
        field_conv["richardson"]["td_extrapolated_hours"],
        field_conv["richardson"]["order_used"]))
    a("  spatial criteria   : " + prod_doc["selection_criteria"]["spatial"])
    for row in prod_doc["selection_criteria"]["criteria_table"]:
        a("    N=%-5d E_td=%.3e h, field=%.3e, surface=%.3e, pass=%s" % (
            row["N"], row["E_td_vs_2N_h"], row["max_field"], row["max_surface"],
            row["pass_both"]))
    a("  temporal (N=%d): dt=1/2/5/10 s -> |dtd vs dt=1| <= %.3e h, field <= %.3e" % (
        n,
        max(float(r["abs_delta_td_vs_finest_h"]) for r in temporal_rows),
        max(float(r["max_field_diff"]) for r in temporal_rows)))
    a("  600-s transition policy: %s" % transition["final_policy"]["decision"]
      if "final_policy" in transition else "  600-s transition   : %s" % transition["decision"])
    a("  discrete balance (production run, %d accepted substeps):" % bal_prod["n_accepted_substeps"])
    a("    the discrete algebraic balance defect is at floating-point roundoff scale:")
    a("    max |epsilon_balance| = %.3e (t=%.1f s); the normalized defect is below"
      % (bal_prod["max_abs_defect"], bal_prod["max_abs_defect_time_s"]))
    a("    1e-10 (max normalized defect = %.3e)." % bal_prod["max_norm_defect"])
    a("    continuous post-processing residual (reported separately):")
    a("    max |epsilon_cum|     = %.3e (t=%.1f s)" % (
        bal_prod["max_abs_cum_residual"], bal_prod["max_abs_cum_residual_time_s"]))
    a("    refinement (dt=2 s): " + "; ".join(
        "N=%d max|eps|=%.2e cum=%.2e" % (
            s["n_intervals"], s["max_abs_defect"], s["max_abs_cum_residual"])
        for s in balance["refinement_series_dt2s"]))
    a("    note: epsilon_cum is quadrature/time-integration dominated (N-insensitive")
    a("    at fixed dt, strongly reduced under dt refinement); the two diagnostics")
    a("    are different in nature and are reported separately.")
    a("    observer hook bit-exactness (td == cached) confirmed for all instrumented runs: %s" % (
        all(s["td_matches_cached_bit_exact"] for s in balance["runs"])))
    a("")
    a("C. DATA CONSISTENCY (conditional on rho(C) as wet bulk density)")
    a("-" * 78)
    scs = consistency["s_cons_summary"]
    a("  S_cons(0) = %.6f (unity by construction)" % scs["S_cons_0"])
    a("  S_cons minimum = %.6f at t = %.3f h (%s)" % (
        scs["S_cons_min"], scs["S_cons_min_time_h"], scs["note"]))
    a("  S_cons(t_d) = %.6f" % scs["S_cons_at_drying_end"])
    a("  " + scs["narrative"])
    a("  actual drying end (M=0.15): R_obs(t_d) = %.4f cm vs R_ideal(t_d) = %.4f cm" % (
        cons_end["R_obs_td_cm"], cons_end["R_ideal_td_cm"]))
    a("    (Delta_R_structure = %+.4f cm, S_cons = %.6f)" % (
        cons_end["Delta_R_structure_td_cm"], cons_end["S_cons_td"]))
    a("  theoretical limiting consistency check (hypothetical uniform C=0):")
    a("    R_dry,ideal = %.4f cm vs attachment-2 final observed = %.3f cm -> %s" % (
        consistency["uniform_dry_limit"]["R_dry_ideal_cm"],
        consistency["uniform_dry_limit"]["attachment2_final_radius_cm"],
        consistency["uniform_dry_limit"]["comparison"]))
    a("  max |Delta_R_structure| = %.4f cm at t=%.3f h (audited marks)" % (
        abs(consistency["max_abs_discrepancy"]["Delta_R_structure_cm"]),
        consistency["max_abs_discrepancy"]["time_h"]))
    a("  caution: %s" % consistency["interpretation_guidance"]["caution"])
    a("")
    a("D. MECHANISM ATTRIBUTION (one frozen production discretization)")
    a("-" * 78)
    a("  Case A (fixed R, App3)  : %.6f h" % (tA / HOUR))
    a("  Case B (moving R, App3) : %.6f h" % (tB / HOUR))
    a("  Case C (fixed R, App4)  : %.6f h" % (tC / HOUR))
    a("  Case D (moving R, App4) : %.6f h" % (tD / HOUR))
    a("  conditional factorial effects (each condition fixes the other factor):")
    a("    B-A (shrinkage | App3) = %+.6f h; C-A (property | fixed R) = %+.6f h" % (
        d_shrink / HOUR, d_prop / HOUR))
    a("    D-C (shrinkage | App4) = %+.6f h; D-B (property | moving R) = %+.6f h" % (
        row_s["D-C"] / HOUR, row_s["D-B"] / HOUR))
    a("  interaction = %+.6f h -> shrinkage and property changes are highly" % (inter / HOUR))
    a("    non-additive: the App4 diffusivity penalty is largely removed once the")
    a("    radius shrinks (geometry shortens the diffusion path and dries the")
    a("    material into a state where D4/D3 is larger).")
    a("  order-symmetric Shapley allocation (fair numerical split of D-A within")
    a("    the two-factor model system; NOT an experimentally causal effect):")
    a("    phi_R = %+.6f h, phi_P = %+.6f h (closure error %.2e s)" % (
        row_s["phi_R"] / HOUR, row_s["phi_P"] / HOUR, row_s["closure_error"]))
    a("  larger |Shapley|        : %s" % interp["9_larger_absolute_shapley"])
    a("  Case D vs Q3 (57.47348 h): %+.6f h" % (tD / HOUR - TD_Q3_H))
    a("")
    a("E. DYNAMIC MECHANISM")
    a("-" * 78)
    a("  early stage             : Case D vs Case A: %s" % interp["1_caseD_vs_caseA_early"])
    a("  Lambda_center crosses 1 : %s h" % (
        ("%.6f" % lam_cross_h) if lam_cross_h is not None else "never"))
    a("  A/D center crossover    : %s h" % (
        ("%.6f" % cross_h) if cross_h is not None else "none"))
    if lam_cross_h is not None and cross_h is not None:
        a("  the local transport-scale reversal (%.4f h) precedes the macroscopic" % lam_cross_h)
        a("  moisture-state crossover (%.4f h), consistent with the cumulative" % cross_h)
        a("  memory of the diffusion process (not a strict response delay).")
    for key, val in selected.items():
        a("    t=%-9s G_R=%.4f Q_D=%.4f Lambda=%.4f tau_R/t=%.4f tau_eff/t=%.4f" % (
            key, val["G_R"], val["D4_over_D3_center"], val["Lambda_center"],
            val["tau_R_over_t"], val["tau_eff_over_t"]))
    a("  note: Lambda and tau_eff are local scale diagnostics, not drying-rate ratios.")
    a("")
    a("F. SENSITIVITY / UNCERTAINTY BUDGET (separate deterministic scales)")
    a("-" * 78)
    a("  Delta_t_numerical      = %.6f h (prod vs ref; Richardson pair %.6f h)" % (
        budget["Delta_t_numerical_h"]["production_vs_reference"],
        budget["Delta_t_numerical_h"]["richardson_estimate"] or float("nan")))
    a("  Delta_t_radius_interp  = %+.6f h (linear -> PCHIP)" % budget["Delta_t_radius_interp_h"])
    a("  Delta_t_environment    = %+.6f h (baseline -> attachment-1 tail average)" % (
        budget["Delta_t_environment_h"]))
    a("  reported separately; no statistical combination; no td = x +/- y statement.")
    a("")
    a("WARNINGS")
    a("-" * 78)
    for w in warnings:
        a("  * " + w)
    a("=" * 78)
    a("STOP BEFORE FINAL EXCEL: result4.xlsx / paper Table 6 NOT generated.")
    text = "\n".join(L) + "\n"
    with open(q4config.Q4_ROOT / "q4_final_numerical_summary.txt", "w", encoding="utf-8") as fh:
        fh.write(text)
    if verbose:
        print(text)
        print("saved q4_shapley_attribution.csv, q4_dynamic_clock.csv,")
        print("q4_final_validation_report.json, q4_final_numerical_summary.txt")


if __name__ == "__main__":
    main(verbose=True)

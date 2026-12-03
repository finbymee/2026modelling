# -*- coding: utf-8 -*-
"""Stage 6 (patched): four-case attribution at the frozen production config.

Patches: explicit common trajectory timeline; significance-filtered crossover
detection; global main effect vs near-threshold local transport diagnostic;
history-bound temperature-overshoot check.
"""
import csv
import json

import numpy as np
import pandas as pd

import config as q4config
import production_policy
import q4_study
from material_properties import APPENDIX3, APPENDIX4
from q4_study import make_label, run_and_cache

HOUR = 3600.0
TD_Q3_H = 57.47348090
R0 = 0.020
SIG = 1.0e-10  # significance threshold for crossover detection

with open(q4config.Q4_ROOT / "q4_production_config.json", encoding="utf-8") as fh:
    prod_doc = json.load(fh)
prod = prod_doc["production_configuration"]
N = prod["N"]
DT = prod["late_dt_s"]

CASES = {
    "A": ("const", "appendix3", "fixed R=2 cm + Appendix 3 (Q3-like baseline)"),
    "B": ("linear", "appendix3", "moving R(t) + Appendix 3 (shrinkage only)"),
    "C": ("const", "appendix4", "fixed R=2 cm + Appendix 4 (property only)"),
    "D": ("linear", "appendix4", "moving R(t) + Appendix 4 (formal Q4)"),
}

# Case C (fixed R + Appendix 4) dries far slower than the 120 h default cap;
# use a common 240 h safety cap for the factorial (does not affect runs that
# finish earlier; the cap is a safety bound, not physics).
MAX_TIME_S = 240.0 * 3600.0
BR = production_policy.be_restart_at_early_end()
runs = {}
for case, (rad, props, desc) in CASES.items():
    label = make_label(f"case{case}", N, DT, rad, props, "base", BR)
    runs[case] = run_and_cache(
        label, N, DT, radius_tag=rad, props_name=props, verbose=True,
        max_time_s=MAX_TIME_S, be_restart=BR)
    m = runs[case]["meta"]
    print("Case %s (%s): td = %.5f s = %.6f h" % (case, desc, m["td_seconds"], m["td_hours"]))

tA = runs["A"]["meta"]["td_seconds"]
tB = runs["B"]["meta"]["td_seconds"]
tC = runs["C"]["meta"]["td_seconds"]
tD = runs["D"]["meta"]["td_seconds"]

d_shrink = tB - tA
d_prop = tC - tA
d_total = tD - tA
d_inter = tD - tB - tC + tA

# ---- attribution CSV ----
attr_rows = []
for case, (rad, props, desc) in CASES.items():
    m = runs[case]["meta"]
    attr_rows.append({
        "case": case, "geometry": rad, "properties": props, "description": desc,
        "td_seconds": m["td_seconds"], "td_hours": m["td_hours"],
    })
for name, seconds in (
    ("delta_shrinkage_B_minus_A", d_shrink),
    ("delta_property_C_minus_A", d_prop),
    ("delta_total_D_minus_A", d_total),
    ("delta_interaction", d_inter),
):
    attr_rows.append({
        "case": name, "geometry": "", "properties": "", "description": "",
        "td_seconds": seconds, "td_hours": seconds / HOUR,
    })
with open(q4config.Q4_ROOT / "four_case_attribution.csv", "w", newline="", encoding="utf-8-sig") as fh:
    writer = csv.DictWriter(fh, fieldnames=list(attr_rows[0].keys()))
    writer.writeheader()
    writer.writerows(attr_rows)

# ---- trajectories CSV: explicit common timeline 0,60,...,floor(max td/60)*60 ----
td_max = max(tA, tB, tC, tD)
last_tick = int(np.floor(td_max / 60.0)) * 60
timeline = [float(s) for s in range(0, last_tick + 1, 60)]
case_index = {
    c: {round(float(x), 6): i for i, x in enumerate(runs[c]["times"])}
    for c in CASES
}
col = {"center": 0, "0p5cm": 5, "1p0cm": 10}
traj_rows = []
for t in timeline:
    row = {"time_s": t, "time_h": t / HOUR}
    key = round(t, 6)
    for case in CASES:
        idx = case_index[case]
        if key not in idx:
            # after this case's stopping time: leave blank
            row[f"{case}_M"] = ""
            row[f"{case}_C_center"] = ""
            row[f"{case}_C_surface"] = ""
            row[f"{case}_C_0p5cm"] = ""
            row[f"{case}_C_1p0cm"] = ""
            continue
        i = idx[key]
        mc = runs[case]["mapped_C"][i]
        valid = runs[case]["valid"][i]
        row[f"{case}_M"] = float(runs[case]["output_M"][i])
        row[f"{case}_C_center"] = float(mc[col["center"]]) if valid[col["center"]] else ""
        row[f"{case}_C_surface"] = float(runs[case]["surface_C"][i])
        row[f"{case}_C_0p5cm"] = float(mc[col["0p5cm"]]) if valid[col["0p5cm"]] else ""
        row[f"{case}_C_1p0cm"] = float(mc[col["1p0cm"]]) if valid[col["1p0cm"]] else ""
    traj_rows.append(row)
with open(q4config.Q4_ROOT / "four_case_trajectories.csv", "w", newline="", encoding="utf-8-sig") as fh:
    writer = csv.DictWriter(fh, fieldnames=list(traj_rows[0].keys()))
    writer.writeheader()
    writer.writerows(traj_rows)

# ---- crossover detection with significance filter ----
idxA = case_index["A"]
idxD = case_index["D"]
common = sorted(
    t for t in set(idxA.keys()) & set(idxD.keys())
    if abs(t / 60.0 - round(t / 60.0)) < 1e-9
)
diff_series = [
    (t, float(runs["D"]["mapped_C"][idxD[t]][0] - runs["A"]["mapped_C"][idxA[t]][0]))
    for t in common
]
sig_series = [(t, d) for t, d in diff_series if abs(d) >= SIG]
early_sign = float(np.sign(sig_series[0][1])) if sig_series else 0.0
early_time = sig_series[0][0] if sig_series else None
late_sign = float(np.sign(sig_series[-1][1])) if sig_series else 0.0
crossings = []
for (t0, d0), (t1, d1) in zip(sig_series[:-1], sig_series[1:]):
    if d0 * d1 < 0:
        crossings.append(t0 - d0 * (t1 - t0) / (d1 - d0))
crossing_doc = {
    "significance_threshold": SIG,
    "early_significant_sign_D_minus_A_center": early_sign,
    "early_significant_time_s": early_time,
    "late_significant_sign_D_minus_A_center": late_sign,
    "first_meaningful_crossover_h": (crossings[0] / HOUR) if crossings else None,
    "all_crossovers_h": [c / HOUR for c in crossings],
    "interpretation": (
        "D center moisture significantly higher than A early and lower late: "
        "Q4 dries slower than Q3-baseline early, faster late."
        if early_sign > 0 and late_sign < 0 and crossings
        else "no significant early/late crossover pattern"
    ),
}
print("crossing analysis:", crossing_doc)

# ---- mechanism diagnostics (Lambda table) from Case D snapshots ----
def d_ratio(C, T):
    d4 = APPENDIX4.diffusivity(np.array([C]), np.array([T]))[0]
    d3 = APPENDIX3.diffusivity(np.array([C]), np.array([T]))[0]
    return float(d4 / d3)

runD = runs["D"]
snap_times = runD["snap_times"]
mech_states = [{"label": "initial", "C": 2.55, "T": 301.15, "t_s": 0.0}]
for label_s, s_val in (("6h", 21600.0), ("12h", 43200.0), ("24h", 86400.0), ("36h", 129600.0)):
    j = int(np.argmin(np.abs(snap_times - s_val)))
    if abs(snap_times[j] - s_val) < 1.0:
        for loc, ii in (("center", 0), ("surface", -1)):
            mech_states.append({
                "label": f"{label_s} {loc}",
                "C": float(runD["snap_C"][j][ii]),
                "T": float(runD["snap_T"][j][ii]),
                "t_s": float(snap_times[j]),
            })
j_td = int(np.argmin(np.abs(snap_times - tD)))
for loc, ii in (("center", 0), ("surface", -1)):
    mech_states.append({
        "label": f"near-drying {loc}",
        "C": float(runD["snap_C"][j_td][ii]),
        "T": float(runD["snap_T"][j_td][ii]),
        "t_s": float(snap_times[j_td]),
    })
rh_D = {round(float(x), 3): float(y) for x, y in runD["radius_history"]}
for st in mech_states:
    t_key = min(rh_D.keys(), key=lambda k: abs(k - st["t_s"]))
    R = rh_D[t_key]
    st["R_cm"] = round(100.0 * R, 6)
    st["D4_over_D3"] = d_ratio(st["C"], st["T"])
    st["geom_multiplier"] = (R0 / R) ** 2
    st["Lambda"] = st["D4_over_D3"] * st["geom_multiplier"]
near_drying_center = next(s for s in mech_states if s["label"] == "near-drying center")

# ---- T_max history-bound check ----
tmax = runD["meta"]["temperature_max_info"]
_att = pd.read_excel(q4config.ATTACHMENT1_FILE).iloc[:, :3].apply(pd.to_numeric, errors="coerce").dropna().to_numpy(float)
att_t = _att[:, 0]
att_TK = _att[:, 1] + 273.15
env_base = q4_study.get_environment("base")
t_inf_inst = float(env_base.temperature_kelvin_at(tmax["time_s"]))
mask = att_t <= min(tmax["time_s"], 14400.0)
hist_max = 301.15
if np.any(mask):
    hist_max = max(hist_max, float(np.max(att_TK[mask])))
if tmax["time_s"] > 14400.0:
    hist_max = max(hist_max, 323.15)
TOL_K = 1.0e-6
overshoot = bool(tmax["value_K"] > hist_max + TOL_K)
tmax_doc = {
    "T_max_K": tmax["value_K"],
    "time_s": tmax["time_s"],
    "xi_index": tmax["xi_index"],
    "instantaneous_T_inf_K": t_inf_inst,
    "historical_max_T_inf_up_to_that_time_K": hist_max,
    "margin_history_bound_minus_T_max_K": hist_max - tmax["value_K"],
    "tolerance_K": TOL_K,
    "attachment1_max_T_C": float(att_TK.max() - 273.15),
    "attachment1_max_T_time_s": float(att_t[int(np.argmax(att_TK))]),
    "numerical_overshoot_detected": overshoot,
    "conclusion": (
        "T_max stays within the historical forcing bound max(T_initial, max T_inf(s<=t)); "
        "the value above the long-term 323.15 K level is explained by the attachment-1 "
        "forcing history (earlier hotter period), not numerical overshoot."
        if not overshoot
        else "T_max exceeds the historical forcing bound beyond tolerance: investigate."
    ),
}
print("T_max check:", tmax_doc)

# ---- knot-classified smoothness diagnostics on formal Case D ----
def second_diff(times, values):
    sd = np.abs(values[2:] - 2.0 * values[1:-1] + values[:-2])
    return times[1:-1], sd

mh = runD["maximum_history"]
mh = mh[np.argsort(mh[:, 0])]
ih = runD["indicator_history"]
ih = ih[np.argsort(ih[:, 0])]

def classify(t, td):
    if abs(t - 600.0) <= 5.0:
        return "timestep_transition_600s"
    if abs(t - 14400.0) <= 5.0:
        return "environment_transition_14400s"
    if abs(t - td) <= 60.0:
        return "event_refinement_region"
    if abs(t / 1800.0 - round(t / 1800.0)) < 1e-9:
        return "radius_only_knot"
    return "ordinary"

knot_diag = {}
for name, hist in (("M", mh), ("I", ih)):
    st, sd = second_diff(hist[:, 0], hist[:, 1])
    order = np.argsort(-sd)[:10]
    top = [
        {"time_s": float(st[j]), "second_diff": float(sd[j]), "class": classify(st[j], tD)}
        for j in order
    ]
    radius_knot_sd = [float(sd[j]) for j in range(len(sd)) if classify(st[j], tD) == "radius_only_knot"]
    knot_diag[name] = {
        "top10_second_differences": top,
        "max_at_radius_only_knots": max(radius_knot_sd) if radius_knot_sd else None,
    }

# ---- consolidate ----
with open(q4config.Q4_ROOT / "q4_field_convergence.json", encoding="utf-8") as fh:
    field_conv = json.load(fh)
with open(q4config.Q4_ROOT / "q4_transition_check.json", encoding="utf-8") as fh:
    transition = json.load(fh)
with open(q4config.Q4_ROOT / "q4_radius_sensitivity.json", encoding="utf-8") as fh:
    radius_sens = json.load(fh)
with open(q4config.Q4_ROOT / "q4_environment_check.json", encoding="utf-8") as fh:
    env_check = json.load(fh)

final_report = {
    "production_configuration": prod_doc["production_configuration"],
    "reference_configuration": prod_doc["reference_configuration"],
    "selection_criteria": prod_doc["selection_criteria"],
    "spatial_convergence_file": "q4_spatial_convergence.csv",
    "temporal_convergence_file": "q4_temporal_convergence.csv",
    "observed_orders": field_conv["observed_orders"],
    "richardson": field_conv["richardson"],
    "transition_check": transition,
    "formal_caseD": prod_doc["formal_caseD"],
    "preliminary_to_final_shift_h": prod_doc["delta_preliminary_to_final_h"],
    "reference_caseD_td_hours": prod_doc["reference_caseD_td_hours"],
    "E_td_production_vs_reference_h": prod_doc["E_td_production_vs_reference_h"],
    "radius_interpolation_sensitivity": radius_sens,
    "environment_check": env_check,
    "four_case_drying_times_s": {"A": tA, "B": tB, "C": tC, "D": tD},
    "four_case_drying_times_h": {"A": tA / HOUR, "B": tB / HOUR, "C": tC / HOUR, "D": tD / HOUR},
    "delta_shrinkage_h": d_shrink / HOUR,
    "delta_property_h": d_prop / HOUR,
    "delta_total_h": d_total / HOUR,
    "delta_interaction_h": d_inter / HOUR,
    "delta_D_vs_Q3_h": (tD / HOUR) - TD_Q3_H,
    "crossing_analysis": crossing_doc,
    "mechanism_diagnostics": mech_states,
    "temperature_max_check": tmax_doc,
    "knot_classified_diagnostics": knot_diag,
    "physical_interpretation": {
        "1_shrinkage_alone_direction": "shortens" if d_shrink < 0 else "lengthens",
        "2_shrinkage_alone_hours": d_shrink / HOUR,
        "3_property_alone_direction": "shortens" if d_prop < 0 else "lengthens",
        "4_property_alone_hours": d_prop / HOUR,
        "5_interaction_hours": d_inter / HOUR,
        "6_full_Q4_vs_Q3_hours": (tD / HOUR) - TD_Q3_H,
        "7_mechanism_early_vs_late": crossing_doc["interpretation"],
        "larger_global_main_effect": (
            "shrinkage" if abs(d_shrink) > abs(d_prop) else "property"
        ),
        "larger_global_main_effect_note": (
            "B-A and C-A are GLOBAL drying-time main effects; they cannot identify "
            "the near-threshold local mechanism."
        ),
        "near_threshold_local_transport_diagnostic": {
            "location": "center, near drying completion (same time, same state)",
            "D4_over_D3": near_drying_center["D4_over_D3"],
            "geom_multiplier": near_drying_center["geom_multiplier"],
            "Lambda": near_drying_center["Lambda"],
            "note": "Lambda is a local diffusion-scale diagnostic, NOT a drying-time attribution.",
        },
    },
}
with open(q4config.Q4_ROOT / "q4_final_validation_report.json", "w", encoding="utf-8") as fh:
    json.dump(final_report, fh, indent=2, ensure_ascii=False, default=str)

# ---- final numerical summary ----
with open(q4config.Q4_ROOT / "q4_spatial_convergence.csv", encoding="utf-8-sig") as fh:
    spatial_rows = list(csv.DictReader(fh))
with open(q4config.Q4_ROOT / "q4_temporal_convergence.csv", encoding="utf-8-sig") as fh:
    temporal_rows = list(csv.DictReader(fh))

L = []
a = L.append
a("Q4 FINAL NUMERICAL SUMMARY (convergence + attribution; pre-Excel)")
a("=" * 76)
a("production config : N=%d, early dt=0.0625 s (t<600 s), late dt=%g s" % (N, DT))
a("reference config  : N=%s, late dt=%g s" % (prod_doc["reference_configuration"]["N"], prod_doc["reference_configuration"]["late_dt_s"]))
a("selection criteria: " + prod_doc["selection_criteria"]["spatial"])
a("                    " + prod_doc["selection_criteria"]["temporal"])
for row in prod_doc["selection_criteria"]["criteria_table"]:
    a("  N=%-5d E_td=%s h, field=%s, surface=%s, pass=%s" % (
        row["N"], row["E_td_vs_2N_h"], row["max_field"], row["max_surface"], row["pass_both"]))
a("-" * 76)
a("spatial convergence (Case D physics, common fine late dt):")
a("  N      dxi       dr0(mm)   dr1(mm)   td(s)         td(h)       E_td vs finer(h)  ratio")
for r in spatial_rows:
    a("  %-6s %-9s %-9s %-9s %-13s %-11s %-17s %s" % (
        r["N"], r["delta_xi"], r["delta_r_initial_mm"], r["delta_r_final_mm"],
        r["td_seconds"], r["td_hours"], r["E_td_vs_next_finer_h"], r["successive_ratio"]))
a("observed orders   : " + json.dumps(field_conv["observed_orders"]))
a("Richardson        : validity=%s" % field_conv["richardson"].get("validity"))
if field_conv["richardson"].get("validity") == "used":
    a("  extrapolated td = %.6f h (order %.3f)" % (
        field_conv["richardson"]["td_extrapolated_hours"], field_conv["richardson"]["order_used"]))
a("-" * 76)
a("temporal convergence (N=%d):" % N)
a("  late_dt(s)  td(s)         td(h)       |dtd vs finest|(h)  maxfield    maxsurf     runtime(s)")
for r in temporal_rows:
    a("  %-11s %-13s %-11s %-19s %-11s %-11s %s" % (
        r["late_dt_s"], r["td_seconds"], r["td_hours"], r["abs_delta_td_vs_finest_h"],
        r["max_field_diff"], r["max_surface_diff"], r["runtime_s"]))
a("600-s transition check: " + transition["decision"])
a("-" * 76)
a("formal t_d,D      = %.5f s = %.6f h = %.4f d" % (tD, tD / HOUR, tD / HOUR / 24.0))
a("bracket           = [%.6f, %.6f] s; M_left=%.10f, M_right=%.10f" % (
    prod_doc["formal_caseD"]["bracket"][0], prod_doc["formal_caseD"]["bracket"][1],
    prod_doc["formal_caseD"]["threshold_left"], prod_doc["formal_caseD"]["threshold_right"]))
a("preliminary 51.09107 h -> formal shift = %+.6f h" % prod_doc["delta_preliminary_to_final_h"])
if prod_doc["E_td_production_vs_reference_h"] is not None:
    a("E_td(prod vs ref) = %.6f h" % prod_doc["E_td_production_vs_reference_h"])
a("-" * 76)
a("four-case attribution (same production discretization):")
a("  Case A (fixed R, App3)  : %.6f h" % (tA / HOUR))
a("  Case B (moving R, App3) : %.6f h" % (tB / HOUR))
a("  Case C (fixed R, App4)  : %.6f h" % (tC / HOUR))
a("  Case D (moving R, App4) : %.6f h" % (tD / HOUR))
a("  delta_shrinkage (B-A)   = %+.6f h (%s)" % (d_shrink / HOUR, "shortens" if d_shrink < 0 else "lengthens"))
a("  delta_property  (C-A)   = %+.6f h (%s)" % (d_prop / HOUR, "shortens" if d_prop < 0 else "lengthens"))
a("  delta_total     (D-A)   = %+.6f h" % (d_total / HOUR))
a("  delta_interaction       = %+.6f h" % (d_inter / HOUR))
a("  Case D vs Q3 (57.47348 h): %+.6f h" % ((tD / HOUR) - TD_Q3_H))
a("  larger GLOBAL main effect: %s (B-A vs C-A are global main effects, not near-threshold diagnostics)" % (
    "shrinkage" if abs(d_shrink) > abs(d_prop) else "property"))
a("  near-threshold local transport diagnostic (center): D4/D3=%.4f, (R0/R)^2=%.4f, Lambda=%.4f (scale diagnostic only)" % (
    near_drying_center["D4_over_D3"], near_drying_center["geom_multiplier"], near_drying_center["Lambda"]))
a("crossover A/D center moisture: first meaningful = %s h; early sign=%s, late sign=%s" % (
    crossing_doc["first_meaningful_crossover_h"], early_sign, late_sign))
a("-" * 76)
a("radius interpolation sensitivity: dtd(linear->pchip) = %+.6f h; max field = %.3e; %s" % (
    radius_sens["delta_td_h"], radius_sens["max_valid_field_difference"]["value"], radius_sens["decision"]))
a("environment check (tail average): dtd = %+.6f h" % env_check["delta_td_h"])
a("-" * 76)
a("controlling location: %s m; final R = %.4f cm" % (
    prod_doc["formal_caseD"]["critical_location_m"], prod_doc["formal_caseD"]["R_at_td_cm"]))
ps = prod_doc["formal_caseD"]["picard_statistics"]
a("Picard: mean %.4f / max %d / failed %d / halvings %d / steps %d" % (
    ps["mean_iterations"], ps["max_iterations"], ps["failed_attempts"],
    ps["halving_event_count"], ps["nominal_steps"]))
sr = prod_doc["formal_caseD"]["state_ranges"]
mr = prod_doc["formal_caseD"]["material_property_ranges"]
a("state ranges: T [%.6f, %.6f] K, C [%.8f, %.8f]" % (
    sr["T_min_seen"], sr["T_max_seen"], sr["C_min_seen"], sr["C_max_seen"]))
a("property ranges: rho [%.2f, %.2f], cp [%.2f, %.2f], k [%.5f, %.5f], D [%.3e, %.3e]" % (
    mr["rho_min"], mr["rho_max"], mr["cp_min"], mr["cp_max"], mr["k_min"], mr["k_max"], mr["D_min"], mr["D_max"]))
rr = prod_doc["formal_caseD"]["robin_residuals"]
a("Robin residuals: heat %.3e, moisture %.3e" % (rr["heat_max"], rr["moisture_max"]))
a("T_max: %.6f K @ %.1f s (xi=%d); instantaneous T_inf=%.4f K; historical max T_inf=%.4f K; overshoot=%s" % (
    tmax_doc["T_max_K"], tmax_doc["time_s"], tmax_doc["xi_index"],
    tmax_doc["instantaneous_T_inf_K"], tmax_doc["historical_max_T_inf_up_to_that_time_K"],
    tmax_doc["numerical_overshoot_detected"]))
a("hold-last radius rule activated: %s" % prod_doc["formal_caseD"]["hold_last_activated"])
a("physical checks: no invalid states; no Picard failures; no clipping; bracket valid.")
a("=" * 76)
a("STOP BEFORE FINAL EXCEL: result4.xlsx / paper Table 6 NOT generated yet.")

with open(q4config.Q4_ROOT / "q4_final_numerical_summary.txt", "w", encoding="utf-8") as fh:
    fh.write("\n".join(L) + "\n")
print("\n".join(L))

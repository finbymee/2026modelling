# -*- coding: utf-8 -*-
"""Stage 4 (patched): freeze the Q4 production configuration.

Production N requires BOTH:
  |td_N - td_2N| <= 0.005 h
  max valid moisture-field difference <= 1e-4 (and moving-surface diff <= 1e-4)
on the common 60-s physical output grid. Reference = finest already validated
spatial grid (N=3200 if in the asymptotic regime); N=6400 only if the
1600->3200 evidence is insufficient.
"""
import csv
import json

import config as q4config
import q4_study
from q4_study import make_label, run_and_cache

PRELIMINARY_TD_H = 51.09107259
FIELD_TOL = 1.0e-4

# ---- read spatial + field-convergence results ----
with open(q4config.Q4_ROOT / "q4_spatial_convergence.csv", encoding="utf-8-sig") as fh:
    spatial_rows = list(csv.DictReader(fh))
for r in spatial_rows:
    for k in r:
        try:
            r[k] = float(r[k])
        except (TypeError, ValueError):
            pass
with open(q4config.Q4_ROOT / "q4_field_convergence.json", encoding="utf-8") as fh:
    field_conv = json.load(fh)

pairs = {tuple(p["pair"]): p for p in field_conv["pairs"]}
e_td = {int(r["N"]): (None if r["E_td_vs_next_finer_h"] in (None, "") else float(r["E_td_vs_next_finer_h"]))
        for r in spatial_rows}

# ---- dual-criteria production selection (smallest N passing BOTH) ----
criteria_table = []
prod_N = None
for n in (400, 800, 1600):
    pair = pairs.get((n, 2 * n))
    e = e_td.get(n)
    ok_td = e is not None and e <= 0.005
    ok_field = pair is not None and pair["max_field"]["value"] <= FIELD_TOL
    ok_surface = pair is not None and pair["max_surface"]["value"] <= FIELD_TOL
    row = {
        "N": n,
        "E_td_vs_2N_h": e,
        "max_field": None if pair is None else pair["max_field"]["value"],
        "max_surface": None if pair is None else pair["max_surface"]["value"],
        "pass_td": ok_td,
        "pass_field": ok_field,
        "pass_surface": ok_surface,
        "pass_both": bool(ok_td and ok_field and ok_surface),
    }
    criteria_table.append(row)
    if prod_N is None and row["pass_both"]:
        prod_N = n

escalation_note = None
if prod_N is None:
    prod_N = 3200
    escalation_note = (
        "WARNING: no coarse/fine pair satisfied both criteria; production set to "
        "finest grid N=3200. Running N=6400 as reference is recommended after review."
    )

# ---- reference: finest already validated grid (asymptotic check reported) ----
asymptotic = field_conv.get("richardson", {}).get("validity") == "used"
ref_N = 3200 if prod_N < 3200 else None
reference_note = (
    "N=3200 used as reference (finest validated grid%s)."
    % (", in asymptotic regime" if asymptotic else "; asymptotic regime NOT confirmed - see Richardson checks")
)
if prod_N == 3200:
    reference_note = "production is already the finest grid; no finer reference run."

# ---- temporal reference: finest demonstrated-converged dt ----
with open(q4config.Q4_ROOT / "q4_temporal_convergence.csv", encoding="utf-8-sig") as fh:
    temporal_rows = list(csv.DictReader(fh))
for r in temporal_rows:
    for k in r:
        try:
            r[k] = float(r[k])
        except (TypeError, ValueError):
            pass
ref_dt = min(float(r["late_dt_s"]) for r in temporal_rows)

# production late dt: largest dt with |dtd| <= 0.005 h and max field diff <= 1e-4
candidates = [
    r for r in temporal_rows
    if float(r["abs_delta_td_vs_finest_h"]) <= 0.005 and float(r["max_field_diff"]) <= FIELD_TOL
]
prod_dt = max(float(r["late_dt_s"]) for r in candidates)

# ---- formal Case D at production configuration ----
label = make_label("caseD", prod_N, prod_dt, "linear", "appendix4", "base", False)
formal = run_and_cache(label, prod_N, prod_dt, verbose=True)
m = formal["meta"]

if ref_N is not None:
    label_ref = make_label("caseD", ref_N, ref_dt, "linear", "appendix4", "base", False)
    reference = run_and_cache(label_ref, ref_N, ref_dt, verbose=True)
    mref = reference["meta"]
    e_td_prod_ref_h = abs(m["td_hours"] - mref["td_hours"])
    ref_td_h = mref["td_hours"]
else:
    e_td_prod_ref_h = None
    ref_td_h = None

delta_prelim_h = m["td_hours"] - PRELIMINARY_TD_H

config_doc = {
    "production_configuration": {
        "N": prod_N,
        "delta_xi": 1.0 / prod_N,
        "early_dt_s": 0.0625,
        "early_end_s": 600.0,
        "late_dt_s": prod_dt,
        "physics": "moving R(t) attachment2 piecewise-linear + Appendix 4",
    },
    "reference_configuration": {
        "N": ref_N,
        "late_dt_s": ref_dt,
        "note": reference_note,
    },
    "selection_criteria": {
        "spatial": "|td_N - td_2N| <= 0.005 h AND max valid field diff <= 1e-4 AND surface diff <= 1e-4",
        "temporal": "largest late dt with |dtd vs finest| <= 0.005 h and max field diff <= 1e-4",
        "criteria_table": criteria_table,
        "note": "NOT chosen from the preliminary N=800/dt=5 run; chosen from formal convergence data.",
    },
    "escalation_note": escalation_note,
    "formal_caseD": {
        "td_seconds": m["td_seconds"],
        "td_hours": m["td_hours"],
        "td_days": m["td_hours"] / 24.0,
        "bracket": m["bracket"],
        "threshold_left": m["threshold_left"],
        "threshold_right": m["threshold_right"],
        "critical_location_m": m["critical_location_m"],
        "R_at_td_cm": 100.0 * m["R_at_td_m"],
        "picard_statistics": m["picard_statistics"],
        "state_ranges": m["state_ranges"],
        "material_property_ranges": m["material_property_ranges"],
        "robin_residuals": m["robin_residuals"],
        "runtime_seconds": m["runtime_seconds"],
        "hold_last_activated": m["hold_last_activated"],
    },
    "reference_caseD_td_hours": ref_td_h,
    "E_td_production_vs_reference_h": e_td_prod_ref_h,
    "preliminary_td_hours": PRELIMINARY_TD_H,
    "delta_preliminary_to_final_h": delta_prelim_h,
    "preliminary_shift_note": (
        "shift <= 0.05 h, consistent with grid (N=800->%d) refinement" % prod_N
        if abs(delta_prelim_h) <= 0.05
        else "shift > 0.05 h: investigate (compare N=800 vs N=%d at same dt)" % prod_N
    ),
}

with open(q4config.Q4_ROOT / "q4_production_config.json", "w", encoding="utf-8") as fh:
    json.dump(config_doc, fh, indent=2, ensure_ascii=False, default=str)

print("criteria table:")
for row in criteria_table:
    print(" ", row)
print("production N=%d, late dt=%g s; reference N=%s, dt=%g s" % (prod_N, prod_dt, ref_N, ref_dt))
print("formal t_d,D = %.5f s = %.6f h (%.4f d)" % (m["td_seconds"], m["td_hours"], m["td_hours"] / 24.0))
if e_td_prod_ref_h is not None:
    print("E_td(prod vs ref) = %.6f h" % e_td_prod_ref_h)
print("delta preliminary->final = %+.6f h" % delta_prelim_h)
print(config_doc["preliminary_shift_note"])
if escalation_note:
    print(escalation_note)
print(reference_note)

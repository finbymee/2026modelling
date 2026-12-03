# -*- coding: utf-8 -*-
"""Stage 3: formal Q4 temporal convergence at fixed N=1600.

late dt in {1, 2, 5, 10} s (dt=1/2 cached from stage 1). Adds dt=0.5 s only
if the dt=1 solution is not clearly converged. Includes the 600-s BDF2
transition hygiene check (baseline vs one BE restart at t=600 s).
Writes q4_temporal_convergence.csv and q4_transition_check.json.
"""
import csv
import json

import config as q4config
import q4_study
from q4_study import compare_pair, make_label, run_and_cache

N = 1600
runs = {}
for late_dt in (1.0, 2.0, 5.0, 10.0):
    label = make_label("caseD", N, late_dt, "linear", "appendix4", "base", False)
    runs[late_dt] = run_and_cache(label, N, late_dt, verbose=True)
    m = runs[late_dt]["meta"]
    print("dt=%5g s: td=%.5f s (%.6f h), runtime=%.1f s" % (
        late_dt, m["td_seconds"], m["td_hours"], m["runtime_seconds"]))

finest = 1.0
cmp21 = compare_pair(runs[2.0], runs[1.0])
gap12 = abs(runs[1.0]["meta"]["td_hours"] - runs[2.0]["meta"]["td_hours"])
if gap12 > 0.005 or cmp21["max_field"]["value"] > 5e-5:
    label = make_label("caseD", N, 0.5, "linear", "appendix4", "base", False)
    runs[0.5] = run_and_cache(label, N, 0.5, verbose=True)
    finest = 0.5
    print("added dt=0.5 s run (escalation: |dtd(1,2)|=%.6f h, field(1,2)=%.3e)" % (
        gap12, cmp21["max_field"]["value"]))

ref = runs[finest]
rows = []
for late_dt in sorted((k for k in runs.keys() if k != finest), reverse=True):
    m = runs[late_dt]["meta"]
    cmp_res = compare_pair(runs[late_dt], ref)
    rows.append({
        "N": N,
        "late_dt_s": late_dt,
        "td_seconds": m["td_seconds"],
        "td_hours": m["td_hours"],
        "delta_td_vs_finest_h": (m["td_seconds"] - ref["meta"]["td_seconds"]) / 3600.0,
        "abs_delta_td_vs_finest_h": abs(m["td_seconds"] - ref["meta"]["td_seconds"]) / 3600.0,
        "max_field_diff": cmp_res["max_field"]["value"],
        "max_field_time_s": cmp_res["max_field"]["time_s"],
        "max_surface_diff": cmp_res["max_surface"]["value"],
        "max_M_diff": cmp_res["max_M"]["value"],
        "picard_mean": m["picard_statistics"]["mean_iterations"],
        "picard_max": m["picard_statistics"]["max_iterations"],
        "failed_attempts": m["picard_statistics"]["failed_attempts"],
        "halving_events": m["picard_statistics"]["halving_event_count"],
        "runtime_s": m["runtime_seconds"],
    })
rows.append({
    "N": N,
    "late_dt_s": finest,
    "td_seconds": ref["meta"]["td_seconds"],
    "td_hours": ref["meta"]["td_hours"],
    "delta_td_vs_finest_h": 0.0,
    "abs_delta_td_vs_finest_h": 0.0,
    "max_field_diff": 0.0,
    "max_field_time_s": None,
    "max_surface_diff": 0.0,
    "max_M_diff": 0.0,
    "picard_mean": ref["meta"]["picard_statistics"]["mean_iterations"],
    "picard_max": ref["meta"]["picard_statistics"]["max_iterations"],
    "failed_attempts": ref["meta"]["picard_statistics"]["failed_attempts"],
    "halving_events": ref["meta"]["picard_statistics"]["halving_event_count"],
    "runtime_s": ref["meta"]["runtime_seconds"],
})
rows.sort(key=lambda r: -r["late_dt_s"])

csv_path = q4config.Q4_ROOT / "q4_temporal_convergence.csv"
with open(csv_path, "w", newline="", encoding="utf-8-sig") as fh:
    writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)

# ---- 600-s BDF2 transition hygiene check (baseline vs BE restart at t=600) ----
transition = {}
for late_dt in (2.0, 5.0):
    base = runs[late_dt]
    label = make_label("caseD", N, late_dt, "linear", "appendix4", "base", True)
    restart = run_and_cache(label, N, late_dt, be_restart=True, verbose=True)
    cmp_res = compare_pair(restart, base)
    transition[f"dt{late_dt:g}"] = {
        "td_baseline_s": base["meta"]["td_seconds"],
        "td_be_restart_s": restart["meta"]["td_seconds"],
        "delta_td_s": restart["meta"]["td_seconds"] - base["meta"]["td_seconds"],
        "max_field_diff": cmp_res["max_field"]["value"],
        "max_surface_diff": cmp_res["max_surface"]["value"],
    }
    print("transition dt=%g: dtd=%.5f s, max field=%.3e" % (
        late_dt, transition[f"dt{late_dt:g}"]["delta_td_s"], cmp_res["max_field"]["value"]))

transition["decision"] = "keep baseline schedule (no BE restart)" if all(
    abs(v["delta_td_s"]) <= 1.0 and v["max_field_diff"] <= 1e-5
    for k, v in transition.items() if k.startswith("dt")
) else "investigate"
json_path = q4config.Q4_ROOT / "q4_transition_check.json"
with open(json_path, "w", encoding="utf-8") as fh:
    json.dump(transition, fh, indent=2, ensure_ascii=False, default=str)
print("saved", csv_path, "and", json_path)

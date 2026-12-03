# -*- coding: utf-8 -*-
"""Stage 2: formal Q4 spatial convergence (Case D physics).

N = 400/800/1600/3200 at the common fine late timestep decided in stage 1.
Writes q4_spatial_convergence.csv and q4_field_convergence.json.
"""
import csv
import json

import numpy as np

import config as q4config
import q4_study
from q4_study import compare_pair, make_label, observed_order, richardson_extrapolate, run_and_cache

with open(q4_study.CACHE_DIR / "stage1_decision.json", encoding="utf-8") as fh:
    LATE_DT = json.load(fh)["spatial_matrix_late_dt"]
print("spatial matrix late dt =", LATE_DT)

NS = [400, 800, 1600, 3200]
runs = {}
for n in NS:
    label = make_label("caseD", n, LATE_DT, "linear", "appendix4", "base", False)
    runs[n] = run_and_cache(label, n, LATE_DT, verbose=True)
    m = runs[n]["meta"]
    print("N=%5d: td=%.5f s (%.6f h), runtime=%.1f s" % (n, m["td_seconds"], m["td_hours"], m["runtime_seconds"]))

rows = []
field_conv = {"late_dt": LATE_DT, "pairs": []}
tds = [runs[n]["meta"]["td_seconds"] for n in NS]
e = [abs(tds[i] - tds[i + 1]) for i in range(len(NS) - 1)]  # E_td vs next finer

for i, n in enumerate(NS):
    m = runs[n]["meta"]
    dxi = 1.0 / n
    dr0 = 0.020 * dxi * 1000.0
    dr1 = 0.012 * dxi * 1000.0
    e_td_h = e[i] / 3600.0 if i < len(e) else None
    ratio = (e[i - 1] / e[i]) if (0 < i < len(e) and e[i] > 0) else None
    rows.append({
        "N": n,
        "delta_xi": dxi,
        "delta_r_initial_mm": dr0,
        "delta_r_final_mm": dr1,
        "late_dt_s": LATE_DT,
        "td_seconds": m["td_seconds"],
        "td_hours": m["td_hours"],
        "E_td_vs_next_finer_h": e_td_h,
        "successive_ratio": ratio,
        "runtime_s": m["runtime_seconds"],
    })

# observed orders from successive triples of E values
orders = []
for i in range(len(e) - 1):
    p = observed_order(e[i], e[i + 1], None)
    if p is not None:
        orders.append({"from_grids": [NS[i], NS[i + 1], NS[i + 2]], "observed_order": p})

# Richardson validity assessment (do NOT auto-use the extrapolated value)
td_seq = [runs[n]["meta"]["td_seconds"] for n in NS]
signs = [float(np.sign(td_seq[i] - td_seq[i + 1])) for i in range(len(td_seq) - 1)]
nonzero_signs = {s for s in signs if s != 0.0}
monotone_approach = len(nonzero_signs) == 1
ratios = [e[i] / e[i + 1] for i in range(len(e) - 1) if e[i + 1] > 0]
ratio_stable = bool(ratios) and (max(ratios) / min(ratios) <= 2.0)
order_vals = [o["observed_order"] for o in orders]
order_plausible = bool(order_vals) and all(0.5 <= p <= 3.0 for p in order_vals)
asymptotic = bool(monotone_approach and ratio_stable and order_plausible and len(e) >= 2)
validity_detail = {
    "td_differences_signed_h": [s and (td_seq[i] - td_seq[i + 1]) / 3600.0 for i, s in enumerate(signs)],
    "monotone_approach": monotone_approach,
    "successive_ratios": ratios,
    "ratio_stable(max/min<=2)": ratio_stable,
    "observed_orders": order_vals,
    "order_plausible(0.5..3)": order_plausible,
}
rich = {"validity": "not used / non-asymptotic", "checks": validity_detail}
if asymptotic:
    p_last = orders[-1]["observed_order"]
    rich = {
        "validity": "used",
        "checks": validity_detail,
        "order_used": p_last,
        "td_extrapolated_seconds": richardson_extrapolate(tds[-2], tds[-1], p_last),
        "td_extrapolated_hours": richardson_extrapolate(tds[-2], tds[-1], p_last) / 3600.0,
        "E_td_finest_pair_h": e[-1] / 3600.0,
    }

for i in range(len(NS) - 1):
    cmp_res = compare_pair(runs[NS[i]], runs[NS[i + 1]])
    cmp_res["pair"] = [NS[i], NS[i + 1]]
    field_conv["pairs"].append(cmp_res)
    print("field %4d vs %4d: max=%.3e @t=%.0f s,r=%.2f cm; surface=%.3e; M=%.3e" % (
        NS[i], NS[i + 1], cmp_res["max_field"]["value"],
        cmp_res["max_field"]["time_s"], cmp_res["max_field"]["radius_cm"],
        cmp_res["max_surface"]["value"], cmp_res["max_M"]["value"]))

csv_path = q4config.Q4_ROOT / "q4_spatial_convergence.csv"
with open(csv_path, "w", newline="", encoding="utf-8-sig") as fh:
    writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)

field_conv["observed_orders"] = orders
field_conv["richardson"] = rich
json_path = q4config.Q4_ROOT / "q4_field_convergence.json"
with open(json_path, "w", encoding="utf-8") as fh:
    json.dump(field_conv, fh, indent=2, ensure_ascii=False, default=str)

print("observed orders:", orders)
print("richardson:", rich)
print("saved", csv_path, "and", json_path)

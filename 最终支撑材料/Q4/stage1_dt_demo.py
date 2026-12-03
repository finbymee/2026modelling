# -*- coding: utf-8 -*-
"""Stage 1: demonstrate late dt=2 s vs 1 s on a representative fine grid (N=1600).

If negligible, the formal spatial matrix may use late dt=2 s (per phase plan).
"""
import json

import q4_study
from q4_study import compare_pair, make_label, run_and_cache

OUT = q4_study.CACHE_DIR / "stage1_decision.json"

rows = []
for late_dt in (1.0, 2.0):
    label = make_label("caseD", 1600, late_dt, "linear", "appendix4", "base", False)
    run = run_and_cache(label, 1600, late_dt, verbose=True)
    rows.append(run)
    m = run["meta"]
    print(
        "N=1600 late_dt=%g s: td=%.5f s (%.6f h), runtime=%.1f s"
        % (late_dt, m["td_seconds"], m["td_hours"], m["runtime_seconds"])
    )

cmp12 = compare_pair(rows[0], rows[1])  # dt=1 (fine) vs dt=2 (coarse)
dtd_h = abs(rows[0]["meta"]["td_hours"] - rows[1]["meta"]["td_hours"])
print("dt 1 vs 2: |dtd| = %.6f h, max field = %.3e, max surface = %.3e, max M = %.3e" % (
    dtd_h, cmp12["max_field"]["value"], cmp12["max_surface"]["value"], cmp12["max_M"]["value"]))

decision = {
    "td_dt1_hours": rows[0]["meta"]["td_hours"],
    "td_dt2_hours": rows[1]["meta"]["td_hours"],
    "abs_dtd_hours": dtd_h,
    "field_comparison_dt1_vs_dt2": cmp12,
    "spatial_matrix_late_dt": 2.0 if (dtd_h <= 0.005 and cmp12["max_field"]["value"] <= 5e-5) else 1.0,
    "note": "spatial matrix uses late dt=2 s only if dt=2 is demonstrably negligible vs dt=1 here",
}
with open(OUT, "w", encoding="utf-8") as fh:
    json.dump(decision, fh, indent=2, ensure_ascii=False, default=str)
print("spatial matrix late dt decision:", decision["spatial_matrix_late_dt"])

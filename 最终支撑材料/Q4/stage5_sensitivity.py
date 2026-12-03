# -*- coding: utf-8 -*-
"""Stage 5: radius-interpolation sensitivity (linear vs PCHIP) and the concise
long-term environment check (baseline 50C/0.05 vs attachment tail average),
both at the frozen production configuration.
"""
import json

import config as q4config
import production_policy
import q4_study
from q4_study import compare_pair, make_label, run_and_cache

with open(q4config.Q4_ROOT / "q4_production_config.json", encoding="utf-8") as fh:
    prod = json.load(fh)["production_configuration"]
N = prod["N"]
DT = prod["late_dt_s"]
BR = production_policy.be_restart_at_early_end()

base_label = make_label("caseD", N, DT, "linear", "appendix4", "base", BR)
base = run_and_cache(base_label, N, DT, be_restart=BR)

# ---- radius interpolation sensitivity ----
pchip_label = make_label("caseD", N, DT, "pchip", "appendix4", "base", BR)
pchip = run_and_cache(pchip_label, N, DT, radius_tag="pchip", be_restart=BR, verbose=True)
cmp_rad = compare_pair(pchip, base)
radius_sensitivity = {
    "config": {"N": N, "late_dt_s": DT, "be_restart_at_early_end": BR},
    "td_linear_s": base["meta"]["td_seconds"],
    "td_pchip_s": pchip["meta"]["td_seconds"],
    "delta_td_s": pchip["meta"]["td_seconds"] - base["meta"]["td_seconds"],
    "delta_td_h": (pchip["meta"]["td_seconds"] - base["meta"]["td_seconds"]) / 3600.0,
    "max_valid_field_difference": cmp_rad["max_field"],
    "surface_difference": cmp_rad["max_surface"],
    "decision": (
        "keep piecewise-linear baseline"
        if abs(pchip["meta"]["td_seconds"] - base["meta"]["td_seconds"]) / 3600.0 <= 0.01
        else "investigate interpolation sensitivity"
    ),
}
with open(q4config.Q4_ROOT / "q4_radius_sensitivity.json", "w", encoding="utf-8") as fh:
    json.dump(radius_sensitivity, fh, indent=2, ensure_ascii=False, default=str)
print("radius interp: dtd = %+.5f s (%.6f h), max field = %.3e" % (
    radius_sensitivity["delta_td_s"], radius_sensitivity["delta_td_h"],
    cmp_rad["max_field"]["value"]))

# ---- environment check ----
env_label = make_label("caseD", N, DT, "linear", "appendix4", "tail", BR)
tail = run_and_cache(env_label, N, DT, env_tag="tail", be_restart=BR, verbose=True)
env = q4_study.get_environment("tail")
environment_check = {
    "config": {"N": N, "late_dt_s": DT, "be_restart_at_early_end": BR},
    "baseline_long_term": {"T_inf_K": 323.15, "C_inf": 0.05},
    "alternative_long_term": {
        "description": "attachment-1 tail average (last 3600 s)",
        "T_inf_C": env.long_temperature_celsius,
        "C_inf": env.long_moisture,
    },
    "td_baseline_s": base["meta"]["td_seconds"],
    "td_tail_average_s": tail["meta"]["td_seconds"],
    "delta_td_s": tail["meta"]["td_seconds"] - base["meta"]["td_seconds"],
    "delta_td_h": (tail["meta"]["td_seconds"] - base["meta"]["td_seconds"]) / 3600.0,
    "note": "concise check only; Q4 conclusion is not an artifact of the exact long-term boundary constant if |delta| is small",
}
with open(q4config.Q4_ROOT / "q4_environment_check.json", "w", encoding="utf-8") as fh:
    json.dump(environment_check, fh, indent=2, ensure_ascii=False, default=str)
print("environment: dtd = %+.5f s (%.6f h)" % (
    environment_check["delta_td_s"], environment_check["delta_td_h"]))

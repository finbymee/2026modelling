# -*- coding: utf-8 -*-
"""Stage 8: production 600-s transition check at the FROZEN production config
(N=1600, late dt=10 s) and, on acceptance, freeze of the BE-restart policy
plus a consistent rerun of every production-trajectory-dependent run.

Test:
  A. baseline variable-step BDF2 transition (cached);
  B. one Backward-Euler restart at t=600 s, then dt=10 s BDF2.

Acceptance: |Delta td| <= 1 s AND max valid field difference small relative
to the accepted production/reference field error (N=1600 vs N=3200 pair).

On acceptance the script reruns (BE restart, common 240 h safety cap):
  formal Case D (= the transition test run B), Cases A/B/C,
  radius-interpolation (PCHIP) and environment (tail-average) sensitivities,
  and the policy-matched reference (N=3200, dt=1 s, BE restart).
It then updates q4_transition_check.json (dt10 entry + final_policy) and
q4_production_config.json (transition policy + new formal Case D + new
policy-matched reference discrepancy), keeping the pre-freeze baseline
formal result for traceability.

The full spatial-convergence matrix is NOT repeated.
"""
import json

import config as q4config
import q4_study
from q4_study import compare_pair, make_label, run_and_cache

N = 1600
DT = 10.0
REF_N = 3200
REF_DT = 1.0
ACCEPT_TD_S = 1.0
MAX_TIME_S = 240.0 * 3600.0

CASES = {
    "A": ("const", "appendix3"),
    "B": ("linear", "appendix3"),
    "C": ("const", "appendix4"),
    "D": ("linear", "appendix4"),
}


def formal_block(meta):
    return {
        "td_seconds": meta["td_seconds"],
        "td_hours": meta["td_hours"],
        "td_days": meta["td_hours"] / 24.0,
        "bracket": meta["bracket"],
        "threshold_left": meta["threshold_left"],
        "threshold_right": meta["threshold_right"],
        "critical_location_m": meta["critical_location_m"],
        "R_at_td_cm": 100.0 * meta["R_at_td_m"],
        "picard_statistics": meta["picard_statistics"],
        "state_ranges": meta["state_ranges"],
        "material_property_ranges": meta["material_property_ranges"],
        "robin_residuals": meta["robin_residuals"],
        "runtime_seconds": meta["runtime_seconds"],
        "hold_last_activated": meta["hold_last_activated"],
    }


def main():
    with open(q4config.Q4_ROOT / "q4_field_convergence.json", encoding="utf-8") as fh:
        field_conv = json.load(fh)
    prod_ref_field = next(
        p["max_field"]["value"] for p in field_conv["pairs"] if p["pair"] == [1600, 3200])

    # ---- 1. production transition check (dt=10) ----
    base_label = make_label("caseD", N, DT, "linear", "appendix4", "base", False)
    base = run_and_cache(base_label, N, DT)  # cached baseline
    re_label = make_label("caseD", N, DT, "linear", "appendix4", "base", True)
    restart = run_and_cache(re_label, N, DT, be_restart=True, verbose=True)

    cmp_res = compare_pair(restart, base)
    dtd_s = restart["meta"]["td_seconds"] - base["meta"]["td_seconds"]
    accept = abs(dtd_s) <= ACCEPT_TD_S and cmp_res["max_field"]["value"] <= prod_ref_field

    dt10_doc = {
        "td_baseline_s": base["meta"]["td_seconds"],
        "td_be_restart_s": restart["meta"]["td_seconds"],
        "delta_td_s": dtd_s,
        "max_field_diff": cmp_res["max_field"]["value"],
        "max_surface_diff": cmp_res["max_surface"]["value"],
        "max_M_diff": cmp_res["max_M"]["value"],
        "picard_baseline": base["meta"]["picard_statistics"],
        "picard_be_restart": restart["meta"]["picard_statistics"],
        "accepted_production_reference_field_error": prod_ref_field,
        "acceptance": {
            "abs_delta_td_s_le_1": abs(dtd_s) <= ACCEPT_TD_S,
            "field_diff_le_production_reference": cmp_res["max_field"]["value"] <= prod_ref_field,
            "passed": accept,
        },
    }
    print("dt=10 transition: dtd=%+.5f s, field=%.3e (prod/ref %.3e), M=%.3e, accept=%s"
          % (dtd_s, cmp_res["max_field"]["value"], prod_ref_field,
             cmp_res["max_M"]["value"], accept), flush=True)

    trans_path = q4config.Q4_ROOT / "q4_transition_check.json"
    with open(trans_path, encoding="utf-8") as fh:
        transition = json.load(fh)
    transition["dt10"] = dt10_doc
    transition["final_policy"] = {
        "be_restart_at_early_end": bool(accept),
        "decision": (
            "adopt one BE restart at the 600-s transition as the frozen production "
            "policy (dt=10 check passed: essentially the same physical result, "
            "and it avoids the very large 0.0625->10 s variable-step ratio)"
            if accept else
            "dt=10 transition check FAILED the acceptance target; keep the "
            "baseline variable-step transition and investigate before freezing"
        ),
    }
    transition["decision"] = transition["final_policy"]["decision"]
    with open(trans_path, "w", encoding="utf-8") as fh:
        json.dump(transition, fh, indent=2, ensure_ascii=False, default=str)
    if not accept:
        print("transition check failed; no rerun performed.", flush=True)
        return

    # ---- 2. consistent rerun of production-trajectory-dependent runs ----
    for case, (rad, props) in CASES.items():
        if case == "D":
            continue  # formal Case D is the transition test run B (cached)
        label = make_label(f"case{case}", N, DT, rad, props, "base", True)
        run_and_cache(label, N, DT, radius_tag=rad, props_name=props,
                      be_restart=True, verbose=True, max_time_s=MAX_TIME_S)
        print("rerun case %s (BE restart) done" % case, flush=True)

    pchip_label = make_label("caseD", N, DT, "pchip", "appendix4", "base", True)
    run_and_cache(pchip_label, N, DT, radius_tag="pchip", be_restart=True, verbose=True)
    print("rerun radius-interpolation sensitivity (BE restart) done", flush=True)

    tail_label = make_label("caseD", N, DT, "linear", "appendix4", "tail", True)
    run_and_cache(tail_label, N, DT, env_tag="tail", be_restart=True, verbose=True)
    print("rerun environment sensitivity (BE restart) done", flush=True)

    ref_label = make_label("caseD", REF_N, REF_DT, "linear", "appendix4", "base", True)
    reference = run_and_cache(ref_label, REF_N, REF_DT, be_restart=True, verbose=True)
    print("policy-matched reference (N=3200, dt=1, BE restart) done", flush=True)

    # ---- 3. update production configuration ----
    prod_path = q4config.Q4_ROOT / "q4_production_config.json"
    with open(prod_path, encoding="utf-8") as fh:
        prod_doc = json.load(fh)
    formal_new = formal_block(restart["meta"])
    prod_doc["pre_freeze_baseline_formal_caseD"] = prod_doc.get("formal_caseD")
    prod_doc["pre_freeze_baseline_reference_caseD_td_hours"] = prod_doc.get(
        "reference_caseD_td_hours")
    prod_doc["production_configuration"]["be_restart_at_early_end"] = True
    prod_doc["production_configuration"]["transition_policy"] = (
        "one Backward-Euler restart at t=600 s, then dt=10 s BDF2 "
        "(frozen by the stage-8 production transition check)")
    prod_doc["formal_caseD"] = formal_new
    prod_doc["reference_configuration"]["be_restart_at_early_end"] = True
    prod_doc["reference_configuration"]["note"] = (
        "N=3200, late dt=1 s, policy-matched BE restart (finest validated grid, "
        "in asymptotic regime).")
    prod_doc["reference_caseD_td_hours"] = reference["meta"]["td_hours"]
    prod_doc["E_td_production_vs_reference_h"] = abs(
        formal_new["td_hours"] - reference["meta"]["td_hours"])
    prod_doc["delta_preliminary_to_final_h"] = (
        formal_new["td_hours"] - prod_doc["preliminary_td_hours"])
    with open(prod_path, "w", encoding="utf-8") as fh:
        json.dump(prod_doc, fh, indent=2, ensure_ascii=False, default=str)

    print("formal Case D (BE restart): td=%.5f s = %.6f h" % (
        formal_new["td_seconds"], formal_new["td_hours"]), flush=True)
    print("policy-matched E_td(prod vs ref) = %.6f h"
          % prod_doc["E_td_production_vs_reference_h"], flush=True)
    print("stage8 complete: policy frozen, production config updated.", flush=True)


if __name__ == "__main__":
    main()

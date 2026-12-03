# -*- coding: utf-8 -*-
"""Gate-1 metric audit (no operator changes).

Audits the Gate-1 reported metrics:
  * prints the exact definitions used for "max relative matrix difference";
  * localizes the entry that produced max absolute matrix difference and
    reports the reference magnitude |A3_entry| at that position;
  * verifies absolute and relative metrics are numerically consistent;
  * confirms the relative discrepancy <= 1e-12 under the stated metric.

Metric definitions (as used in test_operator_regression.py):
  matrix_abs = max over bands {lower, diagonal, upper} of max|A4_band - A3_band|
  matrix_scale = max over bands {lower, diagonal, upper} of max|A3_band|
                 (global infinity-norm-like scale of the Q3 assembled matrix)
  matrix_rel = matrix_abs / matrix_scale
"""
import json
import os

import numpy as np

from test_operator_regression import (  # noqa: E402  (reuses its sys.path setup)
    H_CONV,
    H_MASS,
    R,
    TOL_REL,
    fvm_xi,
    grid_xi,
    make_states,
    q3_fvm,
    q3_grid_mod,
    q3_mat,
)

HERE = os.path.dirname(os.path.abspath(__file__))

METRIC_DEFINITION = {
    "matrix_abs": "max over bands {lower, diagonal, upper} of max|A4_band - A3_band|",
    "matrix_scale": "max over bands {lower, diagonal, upper} of max|A3_band| (global matrix scale)",
    "matrix_rel": "matrix_abs / matrix_scale",
    "tolerance": "matrix_rel <= 1e-12",
}


def run_audit(verbose: bool = True) -> dict:
    worst_abs = None
    max_rel = 0.0
    max_rel_config = None

    for n in (100, 1600):
        q3g = q3_grid_mod.create_grid(R, R / n)
        xig = grid_xi.create_xi_grid(n)
        for state_name, temp, mois in make_states(xig.n_nodes):
            capacity = q3_mat.nodal_heat_capacity(mois)
            face_m = 0.5 * (mois[:-1] + mois[1:])
            face_t = 0.5 * (temp[:-1] + temp[1:])
            k_face = q3_mat.thermal_conductivity(face_m)
            d_face = q3_mat.diffusivity(face_m, face_t)
            for dt in (0.0625, 5.0):
                for scheme_name, first_step, dt_prev in (
                    ("BE", True, dt),
                    ("BDF2-w1", False, dt),
                ):
                    a0, _, _ = q3_fvm.bdf_coefficients(dt, dt_prev, first_step)
                    for eq_name, cap, fprop, btc in (
                        ("heat", capacity, k_face, H_CONV),
                        ("moisture", 1.0, d_face, H_MASS),
                    ):
                        sys3 = q3_fvm.assemble_implicit_system(
                            q3g, dt, cap, fprop, btc, accumulation_coefficient=a0
                        )
                        sys4 = fvm_xi.assemble_implicit_system_xi(
                            xig, R, dt, cap, fprop, btc, accumulation_coefficient=a0
                        )
                        scale = float(
                            max(
                                np.max(np.abs(sys3.lower)),
                                np.max(np.abs(sys3.diagonal)),
                                np.max(np.abs(sys3.upper)),
                            )
                        )
                        config_tag = dict(
                            n=n, state=state_name, dt=dt, scheme=scheme_name, equation=eq_name
                        )
                        mat_abs = 0.0
                        for band_name, diff, ref in (
                            ("lower", sys4.lower - sys3.lower, sys3.lower),
                            ("diagonal", sys4.diagonal - sys3.diagonal, sys3.diagonal),
                            ("upper", sys4.upper - sys3.upper, sys3.upper),
                        ):
                            j = int(np.argmax(np.abs(diff)))
                            val = float(abs(diff[j]))
                            mat_abs = max(mat_abs, val)
                            if worst_abs is None or val > worst_abs["abs_difference"]:
                                entry_mag = float(abs(ref[j]))
                                worst_abs = dict(
                                    config=config_tag,
                                    band=band_name,
                                    row_index=j,
                                    abs_difference=val,
                                    reference_entry_magnitude=entry_mag,
                                    entry_relative_ratio=val / max(entry_mag, 1e-300),
                                    matrix_scale_of_config=scale,
                                )
                        rel = mat_abs / scale
                        if rel > max_rel:
                            max_rel = rel
                            max_rel_config = config_tag

    # consistency: worst_abs / scale_of_its_config == that config's relative value,
    # and entry-level ratio at the worst-abs entry must also be tiny.
    config_rel = worst_abs["abs_difference"] / worst_abs["matrix_scale_of_config"]
    consistent = bool(
        worst_abs["entry_relative_ratio"] <= TOL_REL
        and config_rel <= TOL_REL
        and max_rel <= TOL_REL
    )

    audit = {
        "metric_definition": METRIC_DEFINITION,
        "worst_abs_entry": worst_abs,
        "relative_difference_at_worst_abs_config": config_rel,
        "recomputed_max_relative_matrix_difference": max_rel,
        "max_relative_config": max_rel_config,
        "tolerance": TOL_REL,
        "consistent": consistent,
        "gate1_pass": bool(max_rel <= TOL_REL),
    }

    if verbose:
        print("=" * 72)
        print("Gate-1 metric audit")
        print("-" * 72)
        for k, v in METRIC_DEFINITION.items():
            print(f"  {k}: {v}")
        print("-" * 72)
        w = worst_abs
        print(
            "  worst abs entry: {band} row {row_index} |diff|={abs_difference:.3e}\n"
            "    config={config}\n"
            "    |A3_entry| at that position = {reference_entry_magnitude:.6e}\n"
            "    entry-level ratio            = {entry_relative_ratio:.3e}\n"
            "    config matrix scale          = {matrix_scale_of_config:.6e}".format(**w)
        )
        print(f"  rel diff at that config      : {config_rel:.3e}")
        print(f"  recomputed max relative diff : {max_rel:.3e}  (config={max_rel_config})")
        print(f"  consistency check            : {'OK' if consistent else 'FAILED'}")
        print(f"  GATE 1 (metric audit)        : {'PASS' if audit['gate1_pass'] else 'FAIL'}")
        print("=" * 72)

    out_path = os.path.join(HERE, "gate1_metric_audit.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(audit, fh, indent=2, ensure_ascii=False, default=str)
    audit["audit_file"] = out_path
    return audit


if __name__ == "__main__":
    run_audit()

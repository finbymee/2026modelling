# -*- coding: utf-8 -*-
"""Operator-level regression gate test (Mode A: Q3-equivalence regression mode).

Gate identities (constant R = 0.02 m, Appendix 3, r_i = R*xi_i), for both the
heat and moisture operators, including center and Robin rows:

    R^2 V_i^xi = V_i^r,
    R^2 G_i^xi = g_i^r,
    R^2 q_s^xi = q_s^r,

plus a direct comparison of the assembled implicit tridiagonal matrices and
RHS vectors between the Q3 physical-r formulation (Q3/grid.py + Q3/fvm.py) and
the new Q4 normalized xi formulation (Q4/grid_xi.py + Q4/fvm_xi.py), and a
one-step solve consistency check.

Reported metrics (worst case over all configurations):
    max absolute matrix difference
    max relative matrix difference
    max RHS difference (abs / rel)
    one-step T difference (abs / rel)
    one-step C difference (abs / rel)

Practical pass tolerance: 1e-12 relative.
If this test fails, long-time Q4 runs are forbidden.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
Q3_DIR = os.path.join(os.path.dirname(HERE), "Q3")
for _p in (HERE, Q3_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import grid as q3_grid_mod  # noqa: E402  Q3 physical-r grid
import fvm as q3_fvm  # noqa: E402         Q3 physical-r assembly
import material_properties as q3_mat  # noqa: E402  Appendix 3

import grid_xi  # noqa: E402  Q4 fixed-xi grid
import fvm_xi  # noqa: E402   Q4 normalized xi assembly

R = 0.02
H_CONV = 25.0
H_MASS = 8.0e-7
T_INF = 323.15
C_INF = 0.05
TOL_REL = 1.0e-12


def make_states(n_nodes):
    xi = np.linspace(0.0, 1.0, n_nodes)
    states = [
        ("uniform-initial", np.full(n_nodes, 301.15), np.full(n_nodes, 2.55)),
        (
            "mid-drying",
            323.0 - 20.0 * (1.0 - xi**2),
            0.20 + 2.20 * (1.0 - xi**2),
        ),
        (
            "near-threshold",
            323.10 - 1.5 * xi,
            0.05 + 0.10 * (1.0 - xi**2),
        ),
    ]
    rng = np.random.default_rng(20260912)
    states.append(
        (
            "random-seeded",
            305.0 + 18.0 * rng.random(n_nodes),
            0.10 + 2.30 * rng.random(n_nodes),
        )
    )
    return states


def _rel(diff, ref):
    return float(np.max(np.abs(diff)) / np.max(np.abs(ref)))


def run():
    rows = []
    geom_rows = []

    for n in (100, 1600):
        q3g = q3_grid_mod.create_grid(R, R / n)
        xig = grid_xi.create_xi_grid(n)

        # ---- geometry identity: R^2 V^xi == V^r (state independent) ----
        dv = R**2 * xig.volumes - q3g.volumes
        geom_rows.append(("volumes", n, "-", float(np.max(np.abs(dv))), _rel(dv, q3g.volumes)))

        for state_name, temp, mois in make_states(xig.n_nodes):
            capacity = q3_mat.nodal_heat_capacity(mois)
            face_m = 0.5 * (mois[:-1] + mois[1:])
            face_t = 0.5 * (temp[:-1] + temp[1:])
            k_face = q3_mat.thermal_conductivity(face_m)
            d_face = q3_mat.diffusivity(face_m, face_t)

            # ---- geometry identities for G and q_s (both operators) ----
            g_xi_heat = xig.face_factors * k_face / (R**2 * xig.dxi)
            g_r_heat = q3g.face_areas * k_face / q3g.dr
            dg = R**2 * g_xi_heat - g_r_heat
            geom_rows.append(("G_heat", n, state_name, float(np.max(np.abs(dg))), _rel(dg, g_r_heat)))

            g_xi_mois = xig.face_factors * d_face / (R**2 * xig.dxi)
            g_r_mois = q3g.face_areas * d_face / q3g.dr
            dg = R**2 * g_xi_mois - g_r_mois
            geom_rows.append(("G_moisture", n, state_name, float(np.max(np.abs(dg))), _rel(dg, g_r_mois)))

            qs_xi = -xig.surface_factor * H_CONV / R * (temp[-1] - T_INF)
            qs_r = -q3g.surface_area * H_CONV * (temp[-1] - T_INF)
            dqs = abs(R**2 * qs_xi - qs_r)
            geom_rows.append(("qs_heat", n, state_name, dqs, dqs / max(abs(qs_r), 1e-300)))

            qs_xi = -xig.surface_factor * H_MASS / R * (mois[-1] - C_INF)
            qs_r = -q3g.surface_area * H_MASS * (mois[-1] - C_INF)
            dqs = abs(R**2 * qs_xi - qs_r)
            geom_rows.append(("qs_moisture", n, state_name, dqs, dqs / max(abs(qs_r), 1e-300)))

            # ---- assembled implicit matrices / rhs / one-step solve ----
            for dt in (0.0625, 5.0):
                for scheme_name, first_step, dt_prev in (
                    ("BE", True, dt),
                    ("BDF2-w1", False, dt),
                ):
                    a0, a1, a2 = q3_fvm.bdf_coefficients(dt, dt_prev, first_step)
                    for eq_name, cap, fprop, btc, old, prev_old, bval in (
                        ("heat", capacity, k_face, H_CONV, temp, temp * 0.999, T_INF),
                        ("moisture", 1.0, d_face, H_MASS, mois, mois * 1.001, C_INF),
                    ):
                        sys3 = q3_fvm.assemble_implicit_system(
                            q3g, dt, cap, fprop, btc, accumulation_coefficient=a0
                        )
                        sys4 = fvm_xi.assemble_implicit_system_xi(
                            xig, R, dt, cap, fprop, btc, accumulation_coefficient=a0
                        )

                        d_low = sys4.lower - sys3.lower
                        d_dia = sys4.diagonal - sys3.diagonal
                        d_up = sys4.upper - sys3.upper
                        m_abs = max(
                            float(np.max(np.abs(d_low))),
                            float(np.max(np.abs(d_dia))),
                            float(np.max(np.abs(d_up))),
                        )
                        m_scale = float(
                            max(
                                np.max(np.abs(sys3.lower)),
                                np.max(np.abs(sys3.diagonal)),
                                np.max(np.abs(sys3.upper)),
                            )
                        )

                        rhs3 = q3_fvm.implicit_rhs(
                            old, prev_old, a1, a2, sys3.boundary_rhs_coefficient, bval
                        )
                        rhs4 = fvm_xi.implicit_rhs_xi(
                            old, prev_old, a1, a2, sys4.boundary_rhs_coefficient, bval
                        )
                        r_abs = float(np.max(np.abs(rhs4 - rhs3)))
                        r_rel = _rel(rhs4 - rhs3, rhs3)

                        x3 = sys3.solve(rhs3)
                        x4 = sys4.solve(rhs4)
                        s_abs = float(np.max(np.abs(x4 - x3)))
                        s_rel = _rel(x4 - x3, x3)

                        rows.append(
                            dict(
                                n=n,
                                state=state_name,
                                dt=dt,
                                scheme=scheme_name,
                                equation=eq_name,
                                matrix_abs=m_abs,
                                matrix_rel=m_abs / m_scale,
                                rhs_abs=r_abs,
                                rhs_rel=r_rel,
                                step_abs=s_abs,
                                step_rel=s_rel,
                            )
                        )

    def worst(key, equation=None):
        cand = [r for r in rows if equation is None or r["equation"] == equation]
        r = max(cand, key=lambda r: r[key])
        return r[key], r

    geom_max_abs = max(g[3] for g in geom_rows)
    geom_rel = max(g[4] for g in geom_rows)

    w_mat_abs, r1 = worst("matrix_abs")
    w_mat_rel, r2 = worst("matrix_rel")
    w_rhs_abs, r3 = worst("rhs_abs")
    w_rhs_rel, r4 = worst("rhs_rel")
    w_t_abs, r5 = worst("step_abs", "heat")
    w_t_rel, r6 = worst("step_rel", "heat")
    w_c_abs, r7 = worst("step_abs", "moisture")
    w_c_rel, r8 = worst("step_rel", "moisture")

    def fmt(r):
        return "N={n} state={state} dt={dt} {scheme} {equation}".format(**r)

    print("=" * 78)
    print("Q4 operator-level regression gate test (Q4 xi-FVM vs Q3 physical-r FVM)")
    print("configs: N in {100, 1600} x 4 states x dt in {0.0625, 5.0} x {BE, BDF2}")
    print("x {heat, moisture} = %d assembled-system comparisons" % len(rows))
    print("-" * 78)
    print("geometry identities  R^2 V^xi=V^r, R^2 G^xi=g^r, R^2 q_s^xi=q_s^r")
    print("  max abs deviation : %.3e" % geom_max_abs)
    print("  max rel deviation : %.3e" % geom_rel)
    print("-" * 78)
    print("max absolute matrix difference : %.3e   [%s]" % (w_mat_abs, fmt(r1)))
    print("max relative matrix difference : %.3e   [%s]" % (w_mat_rel, fmt(r2)))
    print("max RHS difference (abs / rel) : %.3e / %.3e   [%s]" % (w_rhs_abs, w_rhs_rel, fmt(r3)))
    print("one-step T difference (abs/rel): %.3e / %.3e   [%s]" % (w_t_abs, w_t_rel, fmt(r5)))
    print("one-step C difference (abs/rel): %.3e / %.3e   [%s]" % (w_c_abs, w_c_rel, fmt(r7)))
    print("-" * 78)

    passed = (
        geom_rel <= TOL_REL
        and w_mat_rel <= TOL_REL
        and w_rhs_rel <= TOL_REL
        and w_t_rel <= TOL_REL
        and w_c_rel <= TOL_REL
    )
    print("pass tolerance (relative): %.0e" % TOL_REL)
    print("GATE RESULT: " + ("PASS" if passed else "FAIL"))
    print("=" * 78)

    report = {
        "tolerance_relative": TOL_REL,
        "n_configurations": len(rows),
        "geometry_identity": {
            "max_abs": float(geom_max_abs),
            "max_rel": float(geom_rel),
        },
        "max_abs_matrix_difference": w_mat_abs,
        "max_rel_matrix_difference": w_mat_rel,
        "max_rhs_difference": {"abs": w_rhs_abs, "rel": w_rhs_rel},
        "one_step_T_difference": {"abs": w_t_abs, "rel": w_t_rel},
        "one_step_C_difference": {"abs": w_c_abs, "rel": w_c_rel},
        "passed": bool(passed),
    }
    out_path = os.path.join(HERE, "operator_regression_report.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)
    print("report written: " + out_path)

    if not passed:
        sys.exit(1)


if __name__ == "__main__":
    run()

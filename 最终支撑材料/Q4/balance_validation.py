# -*- coding: utf-8 -*-
"""Part 2: discrete moisture-balance verification for the moving-radius FVM.

The semi-discrete moisture equation summed over all control volumes telescopes
exactly (interior faces cancel, centre face has factor 0), leaving only the
Robin surface contribution:

    sum_i (V_i/pi) BDF(X)_i = (2 h_m / R(t)) (C_inf - X_N)      [= dI_h/dt]

where I_h = sum_i (V_i/pi) X_i is the normalized cross-sectional
area-weighted moisture indicator (NOT a total physical moisture mass).

This module instruments the PRODUCTION solver through its read-only
substep_observer hook and computes, for every accepted substep, the discrete
balance defect

    epsilon_balance^n = summed discrete storage - summed discrete RHS boundary

using the EXACT BE/BDF2 coefficients the solver used (bdf_coefficients) and
the same R(t_{n+1}), C_inf(t_{n+1}) implicit evaluation point.

Separately, a continuous post-processing cumulative residual

    epsilon_cum(t) = I(t) - I(0) + int_0^t (2 h_m / R(s)) (X_s - C_inf) ds

is evaluated by trapezoidal quadrature on the accepted-substep history.

The two diagnostics are different in nature and are reported separately:
  - epsilon_balance: algebraic telescoping defect of the accepted discrete
    system (solver-consistency check, includes linear-solver/Picard roundoff);
  - epsilon_cum: integral-form post-processing residual (mixes the discrete
    solution with an independent quadrature; dominated by quadrature +
    time-discretization error, expected to decrease under refinement).

Runs: one coarse grid (N=400, dt=2), the production grid at the production
timestep (N=1600, dt=10), the production grid at the refinement-series
timestep (N=1600, dt=2), and the reference grid (N=3200, dt=2).

Writes q4_balance_validation.csv and q4_balance_validation.json.
"""
import csv
import json

import numpy as np

import config as q4config
import production_policy
import q4_solver
import q4_study
from grid_xi import create_xi_grid
from material_properties import APPENDIX4
from timestepping import bdf_coefficients

TINY = 1.0e-300

# The production run follows the frozen 600-s transition policy; the dt=2 s
# refinement series stays on the baseline transition as an operator-level
# diagnostic (the policy affects a single step at t=600 s only).
_PROD_BE = production_policy.be_restart_at_early_end()

RUNS = [
    # (tag, n_intervals, late_dt, role, be_restart)
    ("coarse_N400_dt2", 400, 2.0, "coarse grid (refinement series dt=2 s)", False),
    ("prod_N1600_dt10" + ("_berestart" if _PROD_BE else ""),
     1600, 10.0,
     "production grid at production dt=10 s (%s transition)"
     % ("BE-restart" if _PROD_BE else "baseline"), _PROD_BE),
    ("prodgrid_N1600_dt2", 1600, 2.0, "production grid at refinement-series dt=2 s", False),
    ("reference_N3200_dt2", 3200, 2.0, "reference grid (refinement series dt=2 s)", False),
]

CACHE_TAG = {tag: q4config.Q4_ROOT / "study_cache" / f"balance_{tag}.npz"
             for tag, _, _, _, _ in RUNS}


def run_instrumented(tag, n_intervals, late_dt, be_restart=False, verbose=False, force=False):
    """Instrumented Case D run collecting per-substep balance diagnostics."""
    npz_path = CACHE_TAG[tag]
    if npz_path.exists() and not force:
        data = np.load(npz_path)
        return {k: data[k] for k in data.files}

    cfg = q4config.SolverConfig(
        n_intervals=n_intervals, late_dt=float(late_dt),
        be_restart_at_early_end=be_restart)
    params = q4config.ModelParameters()
    env = q4_study.get_environment("base")
    radius_data = q4_study.get_radius("linear")
    xi_grid = create_xi_grid(n_intervals)
    weights = xi_grid.volumes / np.pi  # I_h = sum(weights * X)
    h_m = params.mass_transfer_coefficient

    rows = []

    def observer(t_end, dt, dt_previous, first_step,
                 moisture_old, moisture_previous, moisture_new):
        a0, a1, a2 = bdf_coefficients(dt, dt_previous, first_step, "bdf2")
        radius = radius_data.radius_at(t_end)
        c_inf = float(env.moisture_at(t_end))
        storage = float(np.sum(weights * (
            a0 * moisture_new - a1 * moisture_old - a2 * moisture_previous)) / dt)
        boundary = (2.0 * h_m / radius) * (c_inf - float(moisture_new[-1]))
        defect = storage - boundary
        norm = abs(defect) / max(abs(storage), abs(boundary), TINY)
        rows.append((
            float(t_end), storage, boundary, defect, norm,
            float(np.sum(weights * moisture_new)),
            float(moisture_new[-1]), float(radius), c_inf,
        ))

    result = q4_solver.solve(
        env,
        config=cfg,
        verbose=verbose,
        radius_provider=radius_data.radius_at,
        properties=APPENDIX4,
        substep_observer=observer,
    )

    arr = np.asarray(rows, dtype=float)
    order = np.argsort(arr[:, 0])
    arr = arr[order]
    out = {
        "t_end": arr[:, 0],
        "storage": arr[:, 1],
        "boundary": arr[:, 2],
        "defect": arr[:, 3],
        "norm_defect": arr[:, 4],
        "I_h": arr[:, 5],
        "X_surface": arr[:, 6],
        "radius": arr[:, 7],
        "c_inf": arr[:, 8],
        "td_seconds": np.array([result.drying_time]),
        "runtime_seconds": np.array([result.runtime_seconds]),
    }
    np.savez_compressed(npz_path, **out)
    return out


def summarize(tag, series, cached_td, be_restart=False):
    """Per-run balance metrics: discrete defect + continuous cumulative residual."""
    t = series["t_end"]
    i_h = series["I_h"]
    defect = series["defect"]
    norm = series["norm_defect"]

    params = q4config.ModelParameters()
    h_m = params.mass_transfer_coefficient
    c0 = params.initial_moisture
    env = q4_study.get_environment("base")
    radius_data = q4_study.get_radius("linear")

    # epsilon_cum on the accepted-substep history (prepend exact t=0 state)
    t_ext = np.concatenate(([0.0], t))
    i_ext = np.concatenate(([c0], i_h))
    f0 = (2.0 * h_m / radius_data.radius_at(0.0)) * (c0 - float(env.moisture_at(0.0)))
    f_ext = np.concatenate(([f0],
        (2.0 * h_m / series["radius"]) * (series["X_surface"] - series["c_inf"])))
    cum = np.concatenate(([0.0], np.cumsum(0.5 * (f_ext[1:] + f_ext[:-1]) * np.diff(t_ext))))
    eps_cum = i_ext - c0 + cum

    j_def = int(np.argmax(np.abs(defect)))
    j_norm = int(np.argmax(norm))
    j_cum = int(np.argmax(np.abs(eps_cum)))
    td = float(series["td_seconds"][0])
    return {
        "tag": tag,
        "be_restart_at_early_end": bool(be_restart),
        "n_accepted_substeps": int(len(t)),
        "td_seconds": td,
        "td_hours": td / 3600.0,
        "runtime_seconds": float(series["runtime_seconds"][0]),
        "td_cached_seconds": cached_td,
        "td_matches_cached_bit_exact": (td == cached_td),
        "I0": float(i_ext[0]),
        "I_final": float(i_h[-1]),
        "max_abs_defect": float(abs(defect[j_def])),
        "max_abs_defect_time_s": float(t[j_def]),
        "max_norm_defect": float(norm[j_norm]),
        "max_norm_defect_time_s": float(t[j_norm]),
        "median_norm_defect": float(np.median(norm)),
        "max_abs_cum_residual": float(abs(eps_cum[j_cum])),
        "max_abs_cum_residual_time_s": float(t_ext[j_cum]),
        "final_cum_residual": float(eps_cum[-1]),
        "storage_scale_max_abs": float(np.max(np.abs(series["storage"]))),
        "boundary_scale_max_abs": float(np.max(np.abs(series["boundary"]))),
    }


def main(verbose=True):
    summaries = []
    for tag, n_intervals, late_dt, role, be_restart in RUNS:
        series = run_instrumented(tag, n_intervals, late_dt,
                                  be_restart=be_restart, verbose=verbose)
        cache_label = q4_study.make_label(
            "caseD", n_intervals, late_dt, "linear", "appendix4", "base", be_restart)
        cached = q4_study.load_cache(cache_label)
        s = summarize(tag, series, cached["meta"]["td_seconds"], be_restart=be_restart)
        s["role"] = role
        s["n_intervals"] = n_intervals
        s["late_dt_s"] = late_dt
        summaries.append(s)
        if verbose:
            print(
                "%-22s N=%-5d dt=%-4g steps=%-7d td=%.5f s | "
                "max|defect|=%.3e (norm %.3e) | max|eps_cum|=%.3e | bit-exact=%s"
                % (tag, n_intervals, late_dt, s["n_accepted_substeps"], s["td_seconds"],
                   s["max_abs_defect"], s["max_norm_defect"],
                   s["max_abs_cum_residual"], s["td_matches_cached_bit_exact"]),
                flush=True,
            )

    csv_path = q4config.Q4_ROOT / "q4_balance_validation.csv"
    fields = [
        "tag", "role", "n_intervals", "late_dt_s", "be_restart_at_early_end",
        "n_accepted_substeps",
        "td_seconds", "td_hours", "td_matches_cached_bit_exact",
        "I0", "I_final",
        "max_abs_defect", "max_abs_defect_time_s",
        "max_norm_defect", "max_norm_defect_time_s", "median_norm_defect",
        "max_abs_cum_residual", "max_abs_cum_residual_time_s", "final_cum_residual",
        "storage_scale_max_abs", "boundary_scale_max_abs", "runtime_seconds",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for s in summaries:
            writer.writerow({k: s.get(k) for k in fields})

    series_dt2 = [s for s in summaries if abs(s["late_dt_s"] - 2.0) < 1e-12]
    series_dt2.sort(key=lambda s: s["n_intervals"])
    doc = {
        "terminology": {
            "I_h": "normalized cross-sectional area-weighted moisture indicator "
                   "I_h = 2*sum(V_i^norm X_i) = sum((V_i/pi) X_i); NOT a total "
                   "physical moisture mass",
            "epsilon_balance": "summed discrete storage - summed discrete RHS "
                               "boundary contribution, exact BE/BDF2 operator, "
                               "implicit R(t_{n+1})/C_inf(t_{n+1}) evaluation",
            "epsilon_cum": "continuous post-processing cumulative residual "
                           "I(t)-I(0)+int(2h_m/R)(X_s-C_inf)ds by trapezoidal "
                           "quadrature on the accepted-substep history",
        },
        "notes": [
            "Discrete algebraic residual and continuous post-processing residual "
            "are different diagnostics; reported separately.",
            "Event-refinement (bisection) re-marches are excluded: only accepted "
            "steps of the main march enter the balance history.",
            "td_matches_cached_bit_exact=True proves the observer hook did not "
            "alter the validated numerics.",
            "Production run follows the frozen 600-s transition policy "
            "(be_restart_at_early_end=%s); the dt=2 s refinement series stays "
            "on the baseline transition as an operator-level diagnostic."
            % _PROD_BE,
        ],
        "runs": summaries,
        "refinement_series_dt2s": [
            {
                "n_intervals": s["n_intervals"],
                "max_abs_defect": s["max_abs_defect"],
                "max_norm_defect": s["max_norm_defect"],
                "max_abs_cum_residual": s["max_abs_cum_residual"],
            }
            for s in series_dt2
        ],
        "production_run": next(
            s for s in summaries if s["n_intervals"] == 1600
            and abs(s["late_dt_s"] - 10.0) < 1e-12),
    }
    json_path = q4config.Q4_ROOT / "q4_balance_validation.json"
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, indent=2, ensure_ascii=False, default=str)
    if verbose:
        print("saved", csv_path, "and", json_path, flush=True)
    return doc


if __name__ == "__main__":
    main(verbose=True)

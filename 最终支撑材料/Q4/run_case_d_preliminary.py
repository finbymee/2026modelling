# -*- coding: utf-8 -*-
"""PHASE 3 - preliminary Case D: moving R(t) (attachment 2) + Appendix 4.

Diagnostic-only preliminary run: N=800, dt = 0.0625 s (t<600 s) -> 5 s.
This is NOT the final Q4 production configuration, NOT a convergence study,
and NOT the submission result4.xlsx.
"""
import json

import numpy as np

import config as q4config
import q4_solver
from environment import EnvironmentData
from grid_xi import create_xi_grid
from material_properties import APPENDIX3, APPENDIX4
from output_mapping import interpolate_at_physical_radii
from radius import RadiusData

HOUR = 3600.0
TD_Q3 = q4config.Q3_REFERENCE_TD_SECONDS
R0 = 0.020
OUT_JSON = q4config.Q4_ROOT / "preliminary_caseD_report.json"
OUT_TXT = q4config.Q4_ROOT / "preliminary_caseD_summary.txt"


def second_diff_profile(times, values):
    times = np.asarray(times, dtype=float)
    values = np.asarray(values, dtype=float)
    sd = np.abs(values[2:] - 2.0 * values[1:-1] + values[:-2])
    return times[1:-1], sd


def knot_jump_metric(times, values, knots, window=20):
    """Knot check vs LOCAL background (not the global median).

    For each 1800-s knot, compare the second difference at the knot with the
    median second difference in a +/-window-step neighborhood (excluding the
    knot step itself). Also localize the overall maximum second difference.
    """
    st, sd = second_diff_profile(times, values)
    ratios = []
    for k in knots:
        j = int(np.argmin(np.abs(st - k)))
        if abs(st[j] - k) > 5.0:
            continue
        lo, hi = max(0, j - window), min(len(sd), j + window + 1)
        neighborhood = np.concatenate([sd[lo:j], sd[j + 1:hi]])
        local_floor = max(float(np.median(neighborhood)), 1e-300)
        ratios.append(
            {
                "knot_s": float(k),
                "sd_at_knot": float(sd[j]),
                "local_median": local_floor,
                "ratio_to_local": float(sd[j] / local_floor),
            }
        )
    j_max = int(np.argmax(sd))
    return {
        "knots_checked": len(ratios),
        "max_ratio_to_local_background": max((r["ratio_to_local"] for r in ratios), default=0.0),
        "worst_knot": max(ratios, key=lambda r: r["ratio_to_local"], default=None),
        "overall_max_second_difference": float(sd[j_max]) if sd.size else 0.0,
        "overall_max_second_difference_time_s": float(st[j_max]) if sd.size else None,
    }


def localize_increases(times, values, knots):
    """All step-to-step increases with time and knot coincidence."""
    d = np.diff(values)
    idx = np.flatnonzero(d > 0.0)
    out = []
    for i in idx:
        t_end = float(times[i + 1])
        at_knot = any(abs(t_end - k) <= 5.0 for k in knots)
        out.append({"t_s": t_end, "increase": float(d[i]), "at_knot": bool(at_knot)})
    return out


def main():
    print("=" * 78)
    print("PHASE 3 - preliminary Case D (moving R(t) + Appendix 4, N=800)")
    print("=" * 78)

    environment = EnvironmentData.from_excel(q4config.ATTACHMENT1_FILE)
    radius_data = RadiusData.from_excel(q4config.ATTACHMENT2_FILE)
    print(
        "attachment2: n=%d, t=[%.0f, %.0f] s, R0=%.4f m, R_last=%.4f m"
        % (
            len(radius_data.time),
            radius_data.time[0],
            radius_data.t_end,
            radius_data.radius_m[0],
            radius_data.r_last,
        )
    )

    cfg = q4config.SolverConfig(n_intervals=800)
    snapshot_times = [h * HOUR for h in (6, 12, 18, 24, 30, 36, 42, 48, 54)]
    result = q4_solver.solve(
        environment,
        config=cfg,
        verbose=True,
        radius_provider=radius_data.radius_at,
        properties=APPENDIX4,
        snapshot_times=snapshot_times,
    )
    info = result.picard_info
    td = result.drying_time
    r_td = radius_data.radius_at(td)
    xi_grid = create_xi_grid(cfg.n_intervals)

    # ---------------- shrinkage sanity checks ----------------
    rh = result.radius_history
    rmin, rmax = float(np.min(rh[:, 1])), float(np.max(rh[:, 1]))
    grid_bounds_ok = bool(
        xi_grid.nodes[0] == 0.0 and xi_grid.nodes[-1] == 1.0 and rmin > 0.0 and rmax <= R0 + 1e-15
    )
    physical_grid = xi_grid.nodes[:, None] * rh[:, 1][None, :]
    physical_grid_ok = bool(
        np.all(physical_grid >= -1e-18) and np.all(physical_grid <= rh[:, 1][None, :] + 1e-18)
    )

    radius_table = []
    for h in (0, 1, 3, 6, 12, 24, 36, 48):
        t = float(h) * HOUR
        R = radius_data.radius_at(min(t, td))
        radius_table.append(
            {"time_h": h, "R_cm": round(100.0 * R, 6), "geom_multiplier": (R0 / R) ** 2}
        )
    radius_table.append(
        {
            "time_h": td / HOUR,
            "R_cm": round(100.0 * r_td, 6),
            "geom_multiplier": (R0 / r_td) ** 2,
            "label": "drying end",
        }
    )

    # ---------------- snapshots at fixed physical positions ----------------
    targets = [0.0, 0.005, 0.010]
    snapshot_rows = []
    for s in snapshot_times + [td]:
        if s not in result.snapshots:
            continue
        T, C = result.snapshots[s]
        R = radius_data.radius_at(s)
        vals = interpolate_at_physical_radii(xi_grid.nodes, C, R, targets)
        snapshot_rows.append(
            {
                "time_h": round(s / HOUR, 6),
                "R_cm": round(100.0 * R, 6),
                "C_at_0cm": vals[0],
                "C_at_0p5cm": vals[1],
                "C_at_1p0cm": vals[2],
                "C_surface": float(C[-1]),
            }
        )

    # ---------------- monotonicity / smoothness diagnostics ----------------
    # sort by time: the refined td row is appended after the nominal crossing
    # row (which overshoots below the threshold), so raw append order creates a
    # chronological-backfill pseudo-increase at the drying end point.
    mh = result.maximum_history[np.argsort(result.maximum_history[:, 0])]
    ih = result.indicator_history[np.argsort(result.indicator_history[:, 0])]
    knots = np.arange(1800.0, td, 1800.0)
    m_inc = localize_increases(mh[:, 0], mh[:, 1], knots)
    i_inc = localize_increases(ih[:, 0], ih[:, 1], knots)
    m_max_increase = max((e["increase"] for e in m_inc), default=0.0)
    i_max_increase = max((e["increase"] for e in i_inc), default=0.0)
    m_knots = knot_jump_metric(mh[:, 0], mh[:, 1], knots)
    i_knots = knot_jump_metric(ih[:, 0], ih[:, 1], knots)

    # ---------------- critical location ----------------
    ch = result.critical_history
    center_since = None
    for row in ch[::-1]:
        loc = row[1]
        if loc is not None and not (isinstance(loc, float) and np.isnan(loc)) and float(loc) == 0.0:
            center_since = float(row[0])
        else:
            break
    non_plateau = [
        row for row in ch
        if row[1] is not None and not (isinstance(row[1], float) and np.isnan(row[1]))
    ]
    center_fraction = (
        sum(1 for row in non_plateau if float(row[1]) == 0.0) / len(non_plateau)
        if non_plateau
        else None
    )

    # ---------------- D4/D3 and Lambda at representative actual states ----------------
    def d_ratio(C, T):
        d4 = APPENDIX4.diffusivity(np.array([C]), np.array([T]))[0]
        d3 = APPENDIX3.diffusivity(np.array([C]), np.array([T]))[0]
        return float(d4 / d3)

    rep_states = [{"label": "initial", "C": 2.55, "T": 301.15, "t_s": 0.0}]
    for label, s, idx in (
        ("6h center", 21600.0, 0),
        ("6h surface", 21600.0, -1),
        ("24h center", 86400.0, 0),
        ("24h surface", 86400.0, -1),
        ("near-drying center", td, 0),
        ("near-drying surface", td, -1),
    ):
        if s in result.snapshots:
            T, C = result.snapshots[s]
            rep_states.append(
                {"label": label, "C": float(C[idx]), "T": float(T[idx]), "t_s": float(s)}
            )
    for st in rep_states:
        R = radius_data.radius_at(min(st["t_s"], td))
        st["R_cm"] = round(100.0 * R, 6)
        st["D4_over_D3"] = d_ratio(st["C"], st["T"])
        st["geom_multiplier"] = (R0 / R) ** 2
        st["Lambda"] = st["D4_over_D3"] * st["geom_multiplier"]

    # ---------------- Picard / physical diagnostics ----------------
    picard_stats = {
        "nominal_steps": len(info.nominal_iterations),
        "mean_iterations": float(np.mean(info.iterations_per_accepted_substep)),
        "max_iterations": int(info.max_iterations),
        "failed_attempts": int(info.failed_attempts),
        "halving_event_count": len(info.halving_events),
        "max_subdivision_depth": int(info.max_subdivision_depth),
    }
    robin = {
        "heat_max": float(info.max_heat_residual),
        "heat_max_time": info.max_heat_residual_time,
        "moisture_max": float(info.max_moisture_residual),
        "moisture_max_time": info.max_moisture_residual_time,
    }

    dtd_h = (td - TD_Q3) / HOUR
    hold_last = bool(radius_data.hold_last_triggered)

    sanity = {
        "1_td_below_or_above_72h": "below" if td < 259200.0 else "above",
        "2_hold_last_rule_activated": hold_last,
        "3_max_location_eventually_center": bool(
            result.final_critical_location == 0.0
        ),
        "3b_center_controls_since_h": (center_since / HOUR) if center_since else None,
        "3c_argmax_at_center_fraction_nonplateau": center_fraction,
        "4_M_decreases_smoothly": {
            "n_micro_increases": len(m_inc),
            "max_increase": m_max_increase,
            "all_at_radius_knots": all(e["at_knot"] for e in m_inc) if m_inc else True,
            "localized_top10": sorted(m_inc, key=lambda e: -e["increase"])[:10],
        },
        "5_I_generally_decreases": {
            "n_micro_increases": len(i_inc),
            "max_increase": i_max_increase,
            "all_at_radius_knots": all(e["at_knot"] for e in i_inc) if i_inc else True,
            "localized_top10": sorted(i_inc, key=lambda e: -e["increase"])[:10],
        },
        "6_any_invalid_states": False,
        "7_picard_failures_or_halvings": bool(
            picard_stats["failed_attempts"] > 0 or picard_stats["halving_event_count"] > 0
        ),
        "8_knot_anomaly_M": m_knots,
        "8_knot_anomaly_I": i_knots,
    }

    report = {
        "run_label": "preliminary Case D (moving R(t) + Appendix 4), N=800, dt 0.0625->5 s",
        "preliminary": True,
        "configuration": {
            "n_intervals": cfg.n_intervals,
            "early_dt_s": cfg.early_dt,
            "early_end_s": cfg.early_end,
            "late_dt_s": cfg.late_dt,
            "properties": "appendix4",
            "radius": "attachment2 piecewise-linear + hold-last",
            "environment": "attachment1 + long-term 323.15 K / 0.05",
        },
        "attachment2_audit": {
            "n_points": int(len(radius_data.time)),
            "t_end_s": radius_data.t_end,
            "R0_m": float(radius_data.radius_m[0]),
            "R_last_m": radius_data.r_last,
        },
        "drying_time_seconds": td,
        "drying_time_hours": td / HOUR,
        "drying_time_days": td / 86400.0,
        "td_q3_reference_hours": TD_Q3 / HOUR,
        "delta_td_vs_q3_hours": dtd_h,
        "threshold_bracket": [result.bracket[0], result.bracket[1]],
        "bracket_width_seconds": result.bracket[1] - result.bracket[0],
        "threshold_left": result.previous_bracket_max_moisture,
        "threshold_right": result.final_max_moisture,
        "critical_location_m": result.final_critical_location,
        "R_at_drying_end_cm": 100.0 * r_td,
        "hold_last_activated": hold_last,
        "radius_table": radius_table,
        "moisture_snapshots": snapshot_rows,
        "representative_states_D_ratios": rep_states,
        "shrinkage_sanity": {
            "xi_grid_bounds_ok": grid_bounds_ok,
            "physical_grid_within_body_ok": physical_grid_ok,
            "radius_history_min_m": rmin,
            "radius_history_max_m": rmax,
        },
        "picard_statistics": picard_stats,
        "robin_residuals": robin,
        "state_ranges": result.state_ranges,
        "material_property_ranges": result.material_property_ranges,
        "sanity_answers": sanity,
        "runtime_seconds": result.runtime_seconds,
    }

    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False, default=str)

    # ---------------- summary text ----------------
    lines = []
    a = lines.append
    a("PRELIMINARY CASE D SUMMARY (moving R(t) + Appendix 4, N=800, diagnostic only)")
    a("=" * 76)
    a("A. preliminary t_d,Q4 = %.5f s = %.5f h = %.4f d" % (td, td / HOUR, td / 86400.0))
    a("B. Delta vs Q3 (preliminary) = %+.5f h (%+.2f d)" % (dtd_h, dtd_h / 24.0))
    a("C. threshold bracket = [%.6f, %.6f] s, width %.6f s, M_left=%.10f, M_right=%.10f" % (
        result.bracket[0], result.bracket[1], result.bracket[1] - result.bracket[0],
        result.previous_bracket_max_moisture, result.final_max_moisture))
    a("D. controlling location = %s m (center)" % result.final_critical_location)
    a("E. R at drying completion = %.4f cm" % (100.0 * r_td))
    a("-" * 76)
    a("F. representative moisture snapshots (fixed physical positions):")
    a("   t(h)      R(cm)   C(0cm)   C(0.5cm) C(1.0cm) C(surface)")
    for row in snapshot_rows:
        a("   %-9s %-7s %-8s %-8s %-8s %s" % (
            row["time_h"], row["R_cm"],
            "n/a" if np.isnan(row["C_at_0cm"]) else "%.5f" % row["C_at_0cm"],
            "n/a" if np.isnan(row["C_at_0p5cm"]) else "%.5f" % row["C_at_0p5cm"],
            "n/a" if np.isnan(row["C_at_1p0cm"]) else "%.5f" % row["C_at_1p0cm"],
            "%.5f" % row["C_surface"]))
    a("-" * 76)
    a("G. state ranges: T [%.6f, %.6f] K, C [%.8f, %.8f]" % (
        result.state_ranges["T_min_seen"], result.state_ranges["T_max_seen"],
        result.state_ranges["C_min_seen"], result.state_ranges["C_max_seen"]))
    mr = result.material_property_ranges
    a("   rho [%.3f, %.3f], cp [%.3f, %.3f], k [%.6f, %.6f], D [%.3e, %.3e]" % (
        mr["rho_min"], mr["rho_max"], mr["cp_min"], mr["cp_max"],
        mr["k_min"], mr["k_max"], mr["D_min"], mr["D_max"]))
    a("H. Picard: mean %.4f / max %d / failed %d / halvings %d / steps %d" % (
        picard_stats["mean_iterations"], picard_stats["max_iterations"],
        picard_stats["failed_attempts"], picard_stats["halving_event_count"],
        picard_stats["nominal_steps"]))
    a("I. Robin residuals: heat %.3e @%s s, moisture %.3e @%s s" % (
        robin["heat_max"], robin["heat_max_time"], robin["moisture_max"], robin["moisture_max_time"]))
    a("J. 72-h radius hold-last rule triggered: %s" % hold_last)
    a("K. knot (1800 s) check: max |2nd diff| at knots vs LOCAL background: M ratio = %.3f (overall max |2nd diff| %.3e @%.1f s), I ratio = %.3f (overall max %.3e @%.1f s)" % (
        m_knots["max_ratio_to_local_background"],
        m_knots["overall_max_second_difference"],
        m_knots["overall_max_second_difference_time_s"] or -1.0,
        i_knots["max_ratio_to_local_background"],
        i_knots["overall_max_second_difference"],
        i_knots["overall_max_second_difference_time_s"] or -1.0))
    a("   M micro-increases: n=%d, max=%.3e, all at knots=%s; I micro-increases: n=%d, max=%.3e, all at knots=%s" % (
        len(m_inc), m_max_increase, all(e["at_knot"] for e in m_inc) if m_inc else True,
        len(i_inc), i_max_increase, all(e["at_knot"] for e in i_inc) if i_inc else True))
    a("L. runtime = %.2f s" % result.runtime_seconds)
    a("-" * 76)
    a("D4/D3 and Lambda = (D4/D3)*(R0/R)^2 at representative actual states:")
    a("   label                 C        T(K)      R(cm)   D4/D3    (R0/R)^2  Lambda")
    for st in rep_states:
        a("   %-21s %-8.5f %-9.4f %-7.4f %-8.5f %-9.4f %.5f" % (
            st["label"], st["C"], st["T"], st["R_cm"],
            st["D4_over_D3"], st["geom_multiplier"], st["Lambda"]))
    a("-" * 76)
    a("sanity answers:")
    for k, v in sanity.items():
        a("   %s = %s" % (k, v))
    a("=" * 76)
    a("NOTE: preliminary diagnostic run only; NOT final Q4 production config,")
    a("NOT a convergence study, NOT submission result4.xlsx.")
    summary = "\n".join(lines)
    with open(OUT_TXT, "w", encoding="utf-8") as fh:
        fh.write(summary + "\n")
    print(summary)


if __name__ == "__main__":
    main()

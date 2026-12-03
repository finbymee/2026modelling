# -*- coding: utf-8 -*-
"""Shared helpers for Q4 convergence / sensitivity / attribution studies.

Each run is cached to study_cache/<label>.npz (+ .json sidecar) so study
stages can be rerun incrementally without recomputing finished runs.
"""
import json

import numpy as np

import config as q4config
import q4_solver
from environment import EnvironmentData
from material_properties import APPENDIX3, APPENDIX4
from radius import RadiusData

CACHE_DIR = q4config.Q4_ROOT / "study_cache"
CACHE_DIR.mkdir(exist_ok=True)

TARGET_RADII_M = np.round(np.arange(0.0, 0.020 + 1e-12, 0.001), 12)  # 0..2.0 cm, 0.1 cm step
SNAPSHOT_TIMES = [h * 3600.0 for h in (6, 12, 18, 24, 30, 36, 42, 48, 54)]

_ENV_CACHE = {}
_RADIUS_CACHE = {}
PROPS = {"appendix3": APPENDIX3, "appendix4": APPENDIX4}


def get_environment(tag: str = "base") -> EnvironmentData:
    if tag not in _ENV_CACHE:
        if tag == "base":
            _ENV_CACHE[tag] = EnvironmentData.from_excel(q4config.ATTACHMENT1_FILE)
        elif tag == "tail":
            base = get_environment("base")
            tail_start = max(0.0, base.attachment_end_time - 3600.0)
            tail_t, tail_c = base.tail_average(tail_start)
            _ENV_CACHE[tag] = EnvironmentData.from_excel(
                q4config.ATTACHMENT1_FILE,
                long_temperature_celsius=tail_t,
                long_moisture=tail_c,
            )
        else:
            raise ValueError(f"unknown environment tag: {tag}")
    return _ENV_CACHE[tag]


def get_radius(tag: str):
    if tag == "const":
        return None
    if tag not in _RADIUS_CACHE:
        _RADIUS_CACHE[tag] = RadiusData.from_excel(
            q4config.ATTACHMENT2_FILE, interpolation=tag
        )
    return _RADIUS_CACHE[tag]


def make_label(case, n_intervals, late_dt, radius_tag, props_name, env_tag, be_restart):
    dt_tag = ("%g" % late_dt).replace(".", "p")
    label = f"{case}_N{n_intervals}_dt{dt_tag}_{radius_tag}_{props_name}_{env_tag}"
    if be_restart:
        label += "_berestart"
    return label


def run_and_cache(
    label,
    n_intervals,
    late_dt,
    radius_tag="linear",
    props_name="appendix4",
    env_tag="base",
    be_restart=False,
    force=False,
    verbose=False,
    max_time_s=None,
):
    npz_path = CACHE_DIR / f"{label}.npz"
    json_path = CACHE_DIR / f"{label}.json"
    if npz_path.exists() and json_path.exists() and not force:
        return load_cache(label)

    cfg = q4config.SolverConfig(
        n_intervals=n_intervals,
        late_dt=float(late_dt),
        be_restart_at_early_end=be_restart,
    )
    env = get_environment(env_tag)
    radius_data = get_radius(radius_tag)
    radius_provider = radius_data.radius_at if radius_data is not None else None
    props = PROPS[props_name]
    params = (
        q4config.ModelParameters()
        if max_time_s is None
        else q4config.ModelParameters(max_time=float(max_time_s))
    )

    result = q4_solver.solve(
        env,
        parameters=params,
        config=cfg,
        verbose=verbose,
        radius_provider=radius_provider,
        properties=props,
        snapshot_times=SNAPSHOT_TIMES,
        output_physical_radii=TARGET_RADII_M,
    )
    info = result.picard_info

    snap_times = np.array(sorted(result.snapshots.keys()), dtype=float)
    snap_T = np.array([result.snapshots[s][0] for s in snap_times])
    snap_C = np.array([result.snapshots[s][1] for s in snap_times])
    np.savez_compressed(
        npz_path,
        times=result.times,
        mapped_C=result.mapped_moisture,
        mapped_T=result.mapped_temperature,
        valid=result.mapped_valid,
        output_R=result.output_R,
        output_M=result.output_M,
        surface_C=result.output_surface_C,
        maximum_history=result.maximum_history,
        indicator_history=result.indicator_history,
        radius_history=result.radius_history,
        snap_times=snap_times,
        snap_T=snap_T,
        snap_C=snap_C,
    )
    sidecar = {
        "label": label,
        "config": {
            "n_intervals": n_intervals,
            "early_dt": cfg.early_dt,
            "early_end": cfg.early_end,
            "late_dt": float(late_dt),
            "radius_tag": radius_tag,
            "properties": props_name,
            "environment": env_tag,
            "be_restart_at_early_end": be_restart,
            "max_time_s": None if max_time_s is None else float(max_time_s),
        },
        "td_seconds": float(result.drying_time),
        "td_hours": float(result.drying_time_hours),
        "bracket": [float(result.bracket[0]), float(result.bracket[1])],
        "threshold_left": float(result.previous_bracket_max_moisture),
        "threshold_right": float(result.final_max_moisture),
        "critical_location_m": result.final_critical_location,
        "R_at_td_m": float(result.radius_history[-1, 1]),
        "state_ranges": result.state_ranges,
        "material_property_ranges": result.material_property_ranges,
        "temperature_max_info": {
            "value_K": float(result.temperature_max_info[0]),
            "time_s": float(result.temperature_max_info[1]),
            "xi_index": int(result.temperature_max_info[2]),
        },
        "picard_statistics": {
            "nominal_steps": len(info.nominal_iterations),
            "mean_iterations": float(np.mean(info.iterations_per_accepted_substep)),
            "max_iterations": int(info.max_iterations),
            "failed_attempts": int(info.failed_attempts),
            "halving_event_count": len(info.halving_events),
            "max_subdivision_depth": int(info.max_subdivision_depth),
        },
        "robin_residuals": {
            "heat_max": float(info.max_heat_residual),
            "heat_max_time": info.max_heat_residual_time,
            "moisture_max": float(info.max_moisture_residual),
            "moisture_max_time": info.max_moisture_residual_time,
        },
        "runtime_seconds": float(result.runtime_seconds),
        "hold_last_activated": bool(
            radius_data.hold_last_triggered if radius_data is not None else False
        ),
    }
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(sidecar, fh, indent=2, ensure_ascii=False, default=str)
    return load_cache(label)


def load_cache(label):
    npz_path = CACHE_DIR / f"{label}.npz"
    json_path = CACHE_DIR / f"{label}.json"
    data = np.load(npz_path)
    with open(json_path, encoding="utf-8") as fh:
        sidecar = json.load(fh)
    out = {k: data[k] for k in data.files}
    out["meta"] = sidecar
    return out


def _time_index(run):
    return {round(float(t), 6): i for i, t in enumerate(run["times"])}


def compare_pair(coarse, fine):
    """Field/surface/M comparison on common 60-s times with joint valid mask."""
    idx_c = _time_index(coarse)
    idx_f = _time_index(fine)
    td_lim = min(coarse["meta"]["td_seconds"], fine["meta"]["td_seconds"])
    common = [
        t
        for t in idx_c.keys()
        if t in idx_f and abs(t / 60.0 - round(t / 60.0)) < 1e-9 and t <= td_lim
    ]
    common.sort()

    max_field = {"value": -1.0, "time_s": None, "radius_cm": None}
    max_surface = {"value": -1.0, "time_s": None}
    max_m = {"value": -1.0, "time_s": None}
    abs_sum = 0.0
    count = 0
    radii_cm = 100.0 * TARGET_RADII_M

    for t in common:
        ia = idx_c[t]
        ib = idx_f[t]
        mask = coarse["valid"][ia] & fine["valid"][ib]
        if not np.any(mask):
            continue
        d = coarse["mapped_C"][ia][mask] - fine["mapped_C"][ib][mask]
        abs_sum += float(np.sum(np.abs(d)))
        count += int(np.sum(mask))
        j_local = int(np.argmax(np.abs(d)))
        val = float(abs(d[j_local]))
        if val > max_field["value"]:
            radius_val = radii_cm[mask][j_local]
            max_field = {"value": val, "time_s": float(t), "radius_cm": float(radius_val)}
        ds = abs(float(coarse["surface_C"][ia]) - float(fine["surface_C"][ib]))
        if ds > max_surface["value"]:
            max_surface = {"value": ds, "time_s": float(t)}
        dm = abs(float(coarse["output_M"][ia]) - float(fine["output_M"][ib]))
        if dm > max_m["value"]:
            max_m = {"value": dm, "time_s": float(t)}

    return {
        "max_field": max_field,
        "max_surface": max_surface,
        "max_M": max_m,
        "mean_abs_field": abs_sum / max(count, 1),
        "n_common_times": len(common),
        "n_compared_cells": count,
    }


def observed_order(e_coarse, e_mid, e_fine, ratio=2.0):
    """Observed order from three successive E_td values (signed allowed)."""
    if e_coarse == 0 or e_mid == 0:
        return None
    r = abs(e_coarse / e_mid)
    if r <= 1.0:
        return None
    return float(np.log(r) / np.log(ratio))


def richardson_extrapolate(td_mid, td_fine, p):
    return float(td_fine + (td_fine - td_mid) / (2.0**p - 1.0))

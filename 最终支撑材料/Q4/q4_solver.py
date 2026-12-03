# -*- coding: utf-8 -*-
"""Q4 streaming long-time solver — Mode A (Q3-equivalence regression).

Constant radius R = 0.020 m + Appendix 3 properties. The solver workflow
(time schedule, BDF2 history handling, Picard, adaptive halving, event
detection/refinement, output grid) replicates the frozen Q3 production
solver exactly; the only difference is the normalized xi-domain operator
(proven equivalent in Gate 1). Moving R(t) and Appendix 4 are disabled.
"""
from dataclasses import dataclass, field
from time import perf_counter

import numpy as np

from config import ModelParameters, SolverConfig, constant_radius
from environment import EnvironmentData
from events import critical_analysis, refine_event
from grid_xi import create_xi_grid
from material_properties import APPENDIX3
from output_mapping import interpolate_at_physical_radii
from picard import PicardConvergenceError, bdf2_step
from timestepping import nominal_dt


@dataclass
class PicardInfo:
    nominal_iterations: list = field(default_factory=list)
    accepted_substeps: list = field(default_factory=list)
    iterations_per_accepted_substep: list = field(default_factory=list)
    accepted_substep_end_times: list = field(default_factory=list)
    halving_events: list = field(default_factory=list)
    failed_attempts: int = 0
    max_subdivision_depth: int = 0
    max_heat_residual: float = 0.0
    max_heat_residual_time: float | None = None
    max_moisture_residual: float = 0.0
    max_moisture_residual_time: float | None = None

    @property
    def max_iterations(self) -> int:
        return max(self.iterations_per_accepted_substep, default=0)


@dataclass(frozen=True)
class SolverResult:
    times: np.ndarray
    output_radii: np.ndarray
    moisture: np.ndarray
    temperature: np.ndarray
    paper_times: np.ndarray
    paper_moisture: np.ndarray
    final_temperature: np.ndarray
    final_moisture: np.ndarray
    drying_time: float
    drying_time_hours: float
    bracket: tuple
    previous_bracket_max_moisture: float
    final_max_moisture: float
    final_critical_location: float | None
    critical_history: np.ndarray
    maximum_history: np.ndarray
    picard_info: PicardInfo
    material_property_ranges: dict
    state_ranges: dict
    config: SolverConfig
    parameters: ModelParameters
    scheme: str
    runtime_seconds: float
    snapshots: dict
    radius_history: np.ndarray
    indicator_history: np.ndarray
    mapped_moisture: np.ndarray
    mapped_temperature: np.ndarray
    mapped_valid: np.ndarray
    output_R: np.ndarray
    output_M: np.ndarray
    output_surface_C: np.ndarray
    temperature_max_info: tuple


def _adaptive_step(
    temperature_old,
    moisture_old,
    temperature_previous,
    moisture_previous,
    t_start,
    dt,
    dt_previous,
    first_step,
    environment,
    xi_grid,
    radius_at,
    parameters,
    config,
    scheme,
    info,
    subdivision=0,
    properties=None,
    substep_observer=None,
):
    try:
        temperature_new, moisture_new, iterations, heat_residual, moisture_residual = bdf2_step(
            temperature_old,
            moisture_old,
            temperature_previous,
            moisture_previous,
            dt,
            dt_previous,
            first_step,
            t_start + dt,
            environment,
            xi_grid,
            radius_at(t_start + dt),
            parameters,
            config,
            scheme,
            properties=properties,
        )
        if substep_observer is not None:
            # Read-only diagnostic hook (Part 2 balance validation). Called with
            # the exact accepted-substep states and BDF metadata; never mutates
            # the march. Excluded from refine_event re-marches by construction.
            substep_observer(
                t_end=t_start + dt,
                dt=dt,
                dt_previous=dt_previous,
                first_step=first_step,
                moisture_old=moisture_old,
                moisture_previous=moisture_previous,
                moisture_new=moisture_new,
            )
        return (
            temperature_new,
            moisture_new,
            [(t_start, t_start + dt, iterations, heat_residual, moisture_residual)],
        )
    except PicardConvergenceError:
        info.failed_attempts += 1
        if subdivision >= config.max_time_subdivisions:
            raise
        info.halving_events.append(float(t_start + dt))
        info.max_subdivision_depth = max(info.max_subdivision_depth, subdivision + 1)
        half_dt = 0.5 * dt
        temperature_mid, moisture_mid, first_substeps = _adaptive_step(
            temperature_old,
            moisture_old,
            temperature_previous,
            moisture_previous,
            t_start,
            half_dt,
            dt_previous,
            first_step,
            environment,
            xi_grid,
            radius_at,
            parameters,
            config,
            scheme,
            info,
            subdivision + 1,
            properties=properties,
            substep_observer=substep_observer,
        )
        temperature_new, moisture_new, second_substeps = _adaptive_step(
            temperature_mid,
            moisture_mid,
            temperature_old,
            moisture_old,
            t_start + half_dt,
            half_dt,
            half_dt,
            False,
            environment,
            xi_grid,
            radius_at,
            parameters,
            config,
            scheme,
            info,
            subdivision + 1,
            properties=properties,
            substep_observer=substep_observer,
        )
        return temperature_new, moisture_new, first_substeps + second_substeps


def solve(
    environment: EnvironmentData,
    parameters: ModelParameters | None = None,
    config: SolverConfig | None = None,
    scheme: str = "bdf2",
    verbose: bool = False,
    radius_provider=None,
    properties=None,
    snapshot_times=None,
    output_physical_radii=None,
    substep_observer=None,
) -> SolverResult:
    params = parameters or ModelParameters()
    cfg = config or SolverConfig()
    cfg.validate()
    scheme = scheme.lower()
    if scheme not in {"bdf2", "be"}:
        raise ValueError("scheme must be 'bdf2' or 'be'.")
    if cfg.n_intervals % 20 != 0 or cfg.n_intervals % 4 != 0:
        raise ValueError("n_intervals must be divisible by 20 and 4 for output alignment.")

    props = properties or APPENDIX3
    xi_grid = create_xi_grid(cfg.n_intervals)
    radius_at = (
        radius_provider
        if radius_provider is not None
        else (lambda t: constant_radius(t, params.radius))
    )
    snapshot_targets = sorted({float(s) for s in (snapshot_times or [])})
    snapshots = {}
    map_targets = (
        None
        if output_physical_radii is None
        else np.asarray(output_physical_radii, dtype=float)
    )
    mapped_moisture_rows = []
    mapped_temperature_rows = []
    mapped_valid_rows = []
    output_R_rows = []
    output_M_rows = []
    output_surface_rows = []

    def area_indicator(values):
        # Normalized cross-sectional area-weighted moisture indicator:
        # I(t) = 2 * integral_0^1 X(xi,t) xi dxi = sum(X_i V_i) / pi
        return float(np.sum(values * xi_grid.volumes) / np.pi)

    def record_mapped(Tv, Cv, t_cur):
        """Dynamic physical-grid mapping at output time (NaN outside body)."""
        if map_targets is None:
            return
        R_cur = radius_at(t_cur)
        mapped_moisture_rows.append(
            interpolate_at_physical_radii(xi_grid.nodes, Cv, R_cur, map_targets)
        )
        mapped_temperature_rows.append(
            interpolate_at_physical_radii(xi_grid.nodes, Tv, R_cur, map_targets)
        )
        mapped_valid_rows.append(map_targets <= R_cur * (1.0 + 1.0e-15))
        output_R_rows.append(R_cur)
        output_M_rows.append(float(np.max(Cv)))
        output_surface_rows.append(float(Cv[-1]))
    output_indices = np.linspace(0, cfg.n_intervals, 21, dtype=int)
    paper_indices = np.array(
        [0, cfg.n_intervals // 4, cfg.n_intervals // 2, 3 * cfg.n_intervals // 4, cfg.n_intervals]
    )

    temperature = np.full(xi_grid.n_nodes, params.initial_temperature_k)
    moisture = np.full(xi_grid.n_nodes, params.initial_moisture)
    temperature_previous = temperature.copy()
    moisture_previous = moisture.copy()
    dt_previous = cfg.early_dt
    first_step = True
    info = PicardInfo()

    out_times = [0.0]
    out_temperature = [temperature[output_indices].copy()]
    out_moisture = [moisture[output_indices].copy()]
    paper_times = []
    paper_moisture = []
    maximum_history = [(0.0, params.initial_moisture)]
    critical_history = [(0.0, np.nan, True, cfg.n_intervals + 1)]
    radius_history = [(0.0, radius_at(0.0))]
    indicator_history = [(0.0, area_indicator(moisture))]
    record_mapped(temperature, moisture, 0.0)
    tmax_value = params.initial_temperature_k
    tmax_time = 0.0
    tmax_xi_index = 0
    be_restart_done = False

    state_ranges = {
        "T_min_seen": params.initial_temperature_k,
        "T_max_seen": params.initial_temperature_k,
        "C_min_seen": params.initial_moisture,
        "C_max_seen": params.initial_moisture,
    }
    material_ranges_seen = dict(props.material_ranges(moisture, temperature))

    t = 0.0
    start_time = perf_counter()
    next_progress = 6.0 * 3600.0
    while t < params.max_time:
        dt = nominal_dt(t, cfg)

        if (
            cfg.be_restart_at_early_end
            and not be_restart_done
            and not first_step
            and abs(t - cfg.early_end) < 1.0e-9
        ):
            # numerical-hygiene option: one BE restart at the 600-s transition
            first_step = True
            be_restart_done = True

        old_temperature = temperature
        old_moisture = moisture
        old_temperature_previous = temperature_previous
        old_moisture_previous = moisture_previous
        old_dt_previous = dt_previous
        old_first_step = first_step

        temperature, moisture, accepted = _adaptive_step(
            old_temperature,
            old_moisture,
            old_temperature_previous,
            old_moisture_previous,
            t,
            dt,
            old_dt_previous,
            old_first_step,
            environment,
            xi_grid,
            radius_at,
            params,
            cfg,
            scheme,
            info,
            properties=props,
            substep_observer=substep_observer,
        )
        t_new = t + dt
        info.nominal_iterations.append(sum(item[2] for item in accepted))
        info.accepted_substeps.append(len(accepted))
        actual_last_dt = accepted[-1][1] - accepted[-1][0]
        for _, end_time, iterations, heat_residual, moisture_residual in accepted:
            info.accepted_substep_end_times.append(end_time)
            info.iterations_per_accepted_substep.append(iterations)
            if heat_residual > info.max_heat_residual:
                info.max_heat_residual = heat_residual
                info.max_heat_residual_time = end_time
            if moisture_residual > info.max_moisture_residual:
                info.max_moisture_residual = moisture_residual
                info.max_moisture_residual_time = end_time

        maximum = float(np.max(moisture))
        physical_nodes = xi_grid.physical_radii(radius_at(t_new))
        critical_location, plateau, maximum_set_size = critical_analysis(
            moisture, physical_nodes, cfg.argmax_plateau_tolerance
        )[1:]
        maximum_history.append((t_new, maximum))
        critical_history.append(
            (t_new, np.nan if critical_location is None else critical_location, plateau, maximum_set_size)
        )
        radius_history.append((t_new, radius_at(t_new)))
        indicator_history.append((t_new, area_indicator(moisture)))
        current_tmax = float(np.max(temperature))
        if current_tmax > tmax_value:
            tmax_value = current_tmax
            tmax_time = t_new
            tmax_xi_index = int(np.argmax(temperature))
        state_ranges["T_min_seen"] = min(state_ranges["T_min_seen"], float(np.min(temperature)))
        state_ranges["T_max_seen"] = max(state_ranges["T_max_seen"], float(np.max(temperature)))
        state_ranges["C_min_seen"] = min(state_ranges["C_min_seen"], float(np.min(moisture)))
        state_ranges["C_max_seen"] = max(state_ranges["C_max_seen"], float(np.max(moisture)))
        current_material = props.material_ranges(moisture, temperature)
        for key in material_ranges_seen:
            if key.endswith("_min"):
                material_ranges_seen[key] = min(material_ranges_seen[key], current_material[key])
            elif key.endswith("_max"):
                material_ranges_seen[key] = max(material_ranges_seen[key], current_material[key])

        if maximum < params.threshold_moisture:
            td, ta, previous_max, final_temperature, final_moisture = refine_event(
                old_temperature,
                old_moisture,
                old_temperature_previous,
                old_moisture_previous,
                old_dt_previous,
                old_first_step,
                t,
                t_new,
                environment,
                xi_grid,
                radius_at,
                params,
                cfg,
                scheme,
                properties=props,
            )
            final_max = float(np.max(final_moisture))
            final_critical_location, final_plateau, final_set_size = critical_analysis(
                final_moisture, physical_nodes, cfg.argmax_plateau_tolerance
            )[1:]
            state_ranges["T_min_seen"] = min(state_ranges["T_min_seen"], float(np.min(final_temperature)))
            state_ranges["T_max_seen"] = max(state_ranges["T_max_seen"], float(np.max(final_temperature)))
            state_ranges["C_min_seen"] = min(state_ranges["C_min_seen"], float(np.min(final_moisture)))
            state_ranges["C_max_seen"] = max(state_ranges["C_max_seen"], float(np.max(final_moisture)))
            maximum_history.append((td, final_max))
            critical_history.append(
                (td, np.nan if final_critical_location is None else final_critical_location, final_plateau, final_set_size)
            )
            radius_history.append((td, radius_at(td)))
            indicator_history.append((td, area_indicator(final_moisture)))
            snapshots[float(td)] = (final_temperature.copy(), final_moisture.copy())
            record_mapped(final_temperature, final_moisture, td)
            final_tmax = float(np.max(final_temperature))
            if final_tmax > tmax_value:
                tmax_value = final_tmax
                tmax_time = td
                tmax_xi_index = int(np.argmax(final_temperature))
            out_times.append(td)
            out_temperature.append(final_temperature[output_indices].copy())
            out_moisture.append(final_moisture[output_indices].copy())
            paper_times.append(td)
            paper_moisture.append(final_moisture[paper_indices].copy())
            runtime = perf_counter() - start_time
            if verbose:
                print(
                    f"  t_d={td:.5f}s ({td / 3600:.5f}h), bracket=[{ta:.6f},{td:.6f}], "
                    f"M_left={previous_max:.8g}, M_final={final_max:.8g}",
                    flush=True,
                )
            return SolverResult(
                times=np.asarray(out_times),
                output_radii=physical_nodes[output_indices],
                moisture=np.asarray(out_moisture),
                temperature=np.asarray(out_temperature),
                paper_times=np.asarray(paper_times),
                paper_moisture=np.asarray(paper_moisture),
                final_temperature=final_temperature,
                final_moisture=final_moisture,
                drying_time=td,
                drying_time_hours=td / 3600.0,
                bracket=(ta, td),
                previous_bracket_max_moisture=previous_max,
                final_max_moisture=final_max,
                final_critical_location=final_critical_location,
                critical_history=np.asarray(critical_history, dtype=object),
                maximum_history=np.asarray(maximum_history),
                picard_info=info,
                material_property_ranges=material_ranges_seen,
                state_ranges=state_ranges,
                config=cfg,
                parameters=params,
                scheme=scheme,
                runtime_seconds=runtime,
                snapshots=snapshots,
                radius_history=np.asarray(radius_history),
                indicator_history=np.asarray(indicator_history),
                mapped_moisture=np.asarray(mapped_moisture_rows),
                mapped_temperature=np.asarray(mapped_temperature_rows),
                mapped_valid=np.asarray(mapped_valid_rows),
                output_R=np.asarray(output_R_rows),
                output_M=np.asarray(output_M_rows),
                output_surface_C=np.asarray(output_surface_rows),
                temperature_max_info=(tmax_value, tmax_time, tmax_xi_index),
            )

        temperature_previous = old_temperature
        moisture_previous = old_moisture
        dt_previous = actual_last_dt
        first_step = False
        t = t_new

        if abs(t / cfg.output_dt - round(t / cfg.output_dt)) < 1.0e-9:
            out_times.append(t)
            out_temperature.append(temperature[output_indices].copy())
            out_moisture.append(moisture[output_indices].copy())
            record_mapped(temperature, moisture, t)
        for s in snapshot_targets:
            if abs(t - s) < 1.0e-9 and s not in snapshots:
                snapshots[s] = (temperature.copy(), moisture.copy())
        if t > 0 and abs(t / cfg.paper_output_dt - round(t / cfg.paper_output_dt)) < 1.0e-9:
            paper_times.append(t)
            paper_moisture.append(moisture[paper_indices].copy())
        if verbose and t >= next_progress:
            print(f"  progress: t={t / 3600:.1f} h, max C={maximum:.5f}", flush=True)
            next_progress += 6.0 * 3600.0

    raise RuntimeError("Drying threshold was not reached before max_time.")

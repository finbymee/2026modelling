from dataclasses import dataclass, field
from time import perf_counter

import numpy as np

from config import ModelParameters, SolverConfig
from environment import EnvironmentData
from fvm import assemble_implicit_system, bdf_coefficients, implicit_rhs
from grid import FVGrid, create_grid
from material_properties import diffusivity, material_ranges, nodal_heat_capacity, thermal_conductivity


class PicardConvergenceError(RuntimeError):
    pass


@dataclass
class PicardInfo:
    nominal_iterations: list[int] = field(default_factory=list)
    accepted_substeps: list[int] = field(default_factory=list)
    iterations_per_accepted_substep: list[int] = field(default_factory=list)
    accepted_substep_end_times: list[float] = field(default_factory=list)
    halving_events: list[float] = field(default_factory=list)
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
    radii: np.ndarray
    moisture: np.ndarray
    temperature: np.ndarray
    paper_times: np.ndarray
    paper_moisture: np.ndarray
    all_radii: np.ndarray
    final_temperature: np.ndarray
    final_moisture: np.ndarray
    drying_time: float
    drying_time_hours: float
    bracket: tuple[float, float]
    previous_bracket_max_moisture: float
    final_max_moisture: float
    final_critical_radius: float | None
    critical_history: np.ndarray
    maximum_history: np.ndarray
    picard_info: PicardInfo
    material_property_ranges: dict[str, float]
    state_ranges: dict[str, float]
    config: SolverConfig
    parameters: ModelParameters
    scheme: str
    runtime_seconds: float
    environment_label: str


def _validate_physical_state(temperature, moisture, check_finite=False):
    if check_finite and (
        np.any(~np.isfinite(temperature)) or np.any(~np.isfinite(moisture))
    ):
        raise PicardConvergenceError("Physical state contains NaN or Inf.")
    if np.any(temperature <= 0.0):
        raise PicardConvergenceError("Temperature must remain positive in Kelvin.")
    if np.any(moisture <= 0.0):
        raise PicardConvergenceError("Moisture must remain positive.")


def _surface_residuals(
    temperature_old,
    moisture_old,
    temperature_prev,
    moisture_prev,
    temperature_new,
    moisture_new,
    dt,
    dt_previous,
    first_step,
    t_next,
    environment,
    grid,
    parameters,
    scheme,
):
    a0, a1, a2 = bdf_coefficients(dt, dt_previous, first_step, scheme)
    capacity_surface = nodal_heat_capacity(np.array([moisture_new[-1]]))[0]
    face_conductivity = thermal_conductivity(
        np.array([0.5 * (moisture_new[-2] + moisture_new[-1])])
    )[0]
    heat_accumulation = capacity_surface * grid.volumes[-1] * (
        a0 * temperature_new[-1] - a1 * temperature_old[-1] - a2 * temperature_prev[-1]
    ) / dt
    heat_internal = grid.face_areas[-1] * face_conductivity * (
        temperature_new[-2] - temperature_new[-1]
    ) / grid.dr
    heat_environment = grid.surface_area * parameters.heat_transfer_coefficient * (
        environment.temperature_kelvin_at(t_next) - temperature_new[-1]
    )
    heat_residual = heat_accumulation - heat_internal - heat_environment

    face_diffusivity = diffusivity(
        np.array([0.5 * (moisture_new[-2] + moisture_new[-1])]),
        np.array([0.5 * (temperature_new[-2] + temperature_new[-1])]),
    )[0]
    moisture_accumulation = grid.volumes[-1] * (
        a0 * moisture_new[-1] - a1 * moisture_old[-1] - a2 * moisture_prev[-1]
    ) / dt
    moisture_internal = grid.face_areas[-1] * face_diffusivity * (
        moisture_new[-2] - moisture_new[-1]
    ) / grid.dr
    moisture_environment = grid.surface_area * parameters.mass_transfer_coefficient * (
        environment.moisture_at(t_next) - moisture_new[-1]
    )
    moisture_residual = moisture_accumulation - moisture_internal - moisture_environment
    return float(abs(heat_residual)), float(abs(moisture_residual))


def _bdf2_step(
    temperature_old,
    moisture_old,
    temperature_previous,
    moisture_previous,
    dt,
    dt_previous,
    first_step,
    t_next,
    environment,
    grid,
    parameters,
    config,
    scheme,
):
    a0, a1, a2 = bdf_coefficients(dt, dt_previous, first_step, scheme)
    temperature_m = np.array(temperature_old, dtype=float, copy=True)
    moisture_m = np.array(moisture_old, dtype=float, copy=True)
    _validate_physical_state(temperature_m, moisture_m, check_finite=True)

    converged = False
    for iteration in range(1, config.picard_max_iterations + 1):
        try:
            capacity = nodal_heat_capacity(moisture_m)
            face_moisture = 0.5 * (moisture_m[:-1] + moisture_m[1:])
            face_temperature = 0.5 * (temperature_m[:-1] + temperature_m[1:])
            face_conductivity = thermal_conductivity(face_moisture)
            heat_system = assemble_implicit_system(
                grid,
                dt,
                capacity,
                face_conductivity,
                parameters.heat_transfer_coefficient,
                accumulation_coefficient=a0,
            )
            heat_rhs = implicit_rhs(
                temperature_old,
                temperature_previous,
                a1,
                a2,
                heat_system.boundary_rhs_coefficient,
                float(environment.temperature_kelvin_at(t_next)),
            )
            temperature_new = heat_system.solve(heat_rhs)

            face_diffusivity = diffusivity(face_moisture, face_temperature)
            moisture_system = assemble_implicit_system(
                grid,
                dt,
                1.0,
                face_diffusivity,
                parameters.mass_transfer_coefficient,
                accumulation_coefficient=a0,
            )
            moisture_rhs = implicit_rhs(
                moisture_old,
                moisture_previous,
                a1,
                a2,
                moisture_system.boundary_rhs_coefficient,
                float(environment.moisture_at(t_next)),
            )
            moisture_new = moisture_system.solve(moisture_rhs)
        except (ValueError, FloatingPointError, RuntimeError) as exc:
            raise PicardConvergenceError("Invalid material property or linear solve failure.") from exc

        if np.any(~np.isfinite(temperature_new)) or np.any(~np.isfinite(moisture_new)):
            raise PicardConvergenceError("Picard iterate contains NaN or Inf.")
        _validate_physical_state(temperature_new, moisture_new)

        temperature_error = float(np.max(np.abs(temperature_new - temperature_m)))
        moisture_error = float(np.max(np.abs(moisture_new - moisture_m)))
        if (
            temperature_error <= config.picard_tolerance_temperature
            and moisture_error <= config.picard_tolerance_moisture
        ):
            converged = True
            break
        temperature_m = temperature_new
        moisture_m = moisture_new

    if not converged:
        raise PicardConvergenceError(
            f"Picard iteration did not converge within {config.picard_max_iterations} iterations."
        )

    heat_residual, moisture_residual = _surface_residuals(
        temperature_old,
        moisture_old,
        temperature_previous,
        moisture_previous,
        temperature_new,
        moisture_new,
        dt,
        dt_previous,
        first_step,
        t_next,
        environment,
        grid,
        parameters,
        scheme,
    )
    return temperature_new, moisture_new, iteration, heat_residual, moisture_residual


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
    grid,
    parameters,
    config,
    scheme,
    info,
    subdivision=0,
):
    try:
        temperature_new, moisture_new, iterations, heat_residual, moisture_residual = _bdf2_step(
            temperature_old,
            moisture_old,
            temperature_previous,
            moisture_previous,
            dt,
            dt_previous,
            first_step,
            t_start + dt,
            environment,
            grid,
            parameters,
            config,
            scheme,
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
            grid,
            parameters,
            config,
            scheme,
            info,
            subdivision + 1,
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
            grid,
            parameters,
            config,
            scheme,
            info,
            subdivision + 1,
        )
        return temperature_new, moisture_new, first_substeps + second_substeps


def _critical_analysis(moisture, radii, tolerance):
    maximum = float(np.max(moisture))
    maximum_set = np.flatnonzero(moisture >= maximum - tolerance)
    plateau = bool(len(maximum_set) > 1 and float(np.max(moisture) - np.min(moisture)) <= tolerance)
    if plateau:
        return maximum, None, True, int(len(maximum_set))
    return maximum, float(radii[int(maximum_set[0])]), False, int(len(maximum_set))


def _refine_event(
    temperature_old,
    moisture_old,
    temperature_previous,
    moisture_previous,
    dt_previous,
    first_step,
    t_start,
    t_end,
    environment,
    grid,
    parameters,
    config,
    scheme,
):
    ta = float(t_start)
    tb = float(t_end)
    Ta = np.array(temperature_old, copy=True)
    Ca = np.array(moisture_old, copy=True)
    Tpa = np.array(temperature_previous, copy=True)
    Cpa = np.array(moisture_previous, copy=True)
    dpa = float(dt_previous)
    fa = bool(first_step)
    previous_max = float(np.max(Ca))

    while tb - ta > config.event_refinement_width:
        tm = 0.5 * (ta + tb)
        dtm = tm - ta
        Tm, Cm, _, _, _ = _bdf2_step(
            Ta,
            Ca,
            Tpa,
            Cpa,
            dtm,
            dpa,
            fa,
            tm,
            environment,
            grid,
            parameters,
            config,
            scheme,
        )
        if float(np.max(Cm)) < parameters.threshold_moisture:
            tb = tm
        else:
            Tpa, Ta = Ta, Tm
            Cpa, Ca = Ca, Cm
            dpa = dtm
            fa = False
            ta = tm
            previous_max = float(np.max(Cm))

    Tf, Cf, _, _, _ = _bdf2_step(
        Ta,
        Ca,
        Tpa,
        Cpa,
        tb - ta,
        dpa,
        fa,
        tb,
        environment,
        grid,
        parameters,
        config,
        scheme,
    )
    return tb, ta, previous_max, Tf, Cf


def _material_ranges_from_state(moisture, temperature):
    return material_ranges(moisture, temperature)


def solve(
    environment: EnvironmentData,
    parameters: ModelParameters | None = None,
    config: SolverConfig | None = None,
    scheme: str = "bdf2",
    verbose: bool = False,
    environment_label: str = "baseline",
) -> SolverResult:
    params = parameters or ModelParameters()
    cfg = config or SolverConfig()
    cfg.validate()
    scheme = scheme.lower()
    if scheme not in {"bdf2", "be"}:
        raise ValueError("scheme must be 'bdf2' or 'be'.")
    if cfg.n_intervals % 20 != 0 or cfg.n_intervals % 4 != 0:
        raise ValueError("n_intervals must be divisible by 20 and 4 for output alignment.")

    grid = create_grid(params.radius, params.radius / cfg.n_intervals)
    output_indices = np.linspace(0, cfg.n_intervals, 21, dtype=int)
    paper_indices = np.array([0, cfg.n_intervals // 4, cfg.n_intervals // 2, 3 * cfg.n_intervals // 4, cfg.n_intervals])

    temperature = np.full(grid.n_nodes, params.initial_temperature_k)
    moisture = np.full(grid.n_nodes, params.initial_moisture)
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

    state_ranges = {
        "T_min_seen": params.initial_temperature_k,
        "T_max_seen": params.initial_temperature_k,
        "C_min_seen": params.initial_moisture,
        "C_max_seen": params.initial_moisture,
    }
    material_seen = _material_ranges_from_state(moisture, temperature)
    material_ranges_seen = dict(material_seen)

    t = 0.0
    start_time = perf_counter()
    next_progress = 6.0 * 3600.0
    while t < params.max_time:
        dt = cfg.early_dt if t < cfg.early_end else cfg.late_dt
        if t < cfg.early_end and t + dt > cfg.early_end:
            dt = cfg.early_end - t
        next_output = np.floor(t / cfg.output_dt + 1.0e-12) * cfg.output_dt + cfg.output_dt
        if t + dt > next_output + 1.0e-12:
            dt = next_output - t
        if dt <= 0:
            raise RuntimeError("Non-positive timestep selected.")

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
            grid,
            params,
            cfg,
            scheme,
            info,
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
        critical_radius, plateau, maximum_set_size = _critical_analysis(
            moisture, grid.nodes, cfg.argmax_plateau_tolerance
        )[1:]
        maximum_history.append((t_new, maximum))
        critical_history.append((t_new, np.nan if critical_radius is None else critical_radius, plateau, maximum_set_size))
        state_ranges["T_min_seen"] = min(state_ranges["T_min_seen"], float(np.min(temperature)))
        state_ranges["T_max_seen"] = max(state_ranges["T_max_seen"], float(np.max(temperature)))
        state_ranges["C_min_seen"] = min(state_ranges["C_min_seen"], float(np.min(moisture)))
        state_ranges["C_max_seen"] = max(state_ranges["C_max_seen"], float(np.max(moisture)))
        current_material = _material_ranges_from_state(moisture, temperature)
        for key in material_ranges_seen:
            if key.endswith("_min"):
                material_ranges_seen[key] = min(material_ranges_seen[key], current_material[key])
            elif key.endswith("_max"):
                material_ranges_seen[key] = max(material_ranges_seen[key], current_material[key])

        if maximum < params.threshold_moisture:
            td, ta, previous_max, final_temperature, final_moisture = _refine_event(
                old_temperature,
                old_moisture,
                old_temperature_previous,
                old_moisture_previous,
                old_dt_previous,
                old_first_step,
                t,
                t_new,
                environment,
                grid,
                params,
                cfg,
                scheme,
            )
            final_max = float(np.max(final_moisture))
            final_critical_radius, final_plateau, final_set_size = _critical_analysis(
                final_moisture, grid.nodes, cfg.argmax_plateau_tolerance
            )[1:]
            state_ranges["T_min_seen"] = min(state_ranges["T_min_seen"], float(np.min(final_temperature)))
            state_ranges["T_max_seen"] = max(state_ranges["T_max_seen"], float(np.max(final_temperature)))
            state_ranges["C_min_seen"] = min(state_ranges["C_min_seen"], float(np.min(final_moisture)))
            state_ranges["C_max_seen"] = max(state_ranges["C_max_seen"], float(np.max(final_moisture)))
            maximum_history.append((td, final_max))
            critical_history.append((td, np.nan if final_critical_radius is None else final_critical_radius, final_plateau, final_set_size))
            out_times.append(td)
            out_temperature.append(final_temperature[output_indices].copy())
            out_moisture.append(final_moisture[output_indices].copy())
            paper_times.append(td)
            paper_moisture.append(final_moisture[paper_indices].copy())
            runtime = perf_counter() - start_time
            if verbose:
                print(
                    f"  t_d={td:.3f}s ({td / 3600:.5f}h), bracket=[{ta:.6g},{td:.6g}], "
                    f"M_left={previous_max:.8g}, M_final={final_max:.8g}",
                    flush=True,
                )
            return SolverResult(
                times=np.asarray(out_times),
                radii=grid.nodes[output_indices],
                moisture=np.asarray(out_moisture),
                temperature=np.asarray(out_temperature),
                paper_times=np.asarray(paper_times),
                paper_moisture=np.asarray(paper_moisture),
                all_radii=grid.nodes,
                final_temperature=final_temperature,
                final_moisture=final_moisture,
                drying_time=td,
                drying_time_hours=td / 3600.0,
                bracket=(ta, td),
                previous_bracket_max_moisture=previous_max,
                final_max_moisture=final_max,
                final_critical_radius=final_critical_radius,
                critical_history=np.asarray(critical_history, dtype=object),
                maximum_history=np.asarray(maximum_history),
                picard_info=info,
                material_property_ranges=material_ranges_seen,
                state_ranges=state_ranges,
                config=cfg,
                parameters=params,
                scheme=scheme,
                runtime_seconds=runtime,
                environment_label=environment_label,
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
        if t > 0 and abs(t / cfg.paper_output_dt - round(t / cfg.paper_output_dt)) < 1.0e-9:
            paper_times.append(t)
            paper_moisture.append(moisture[paper_indices].copy())
        if verbose and t >= next_progress:
            print(f"  progress: t={t / 3600:.1f} h, max C={maximum:.5f}", flush=True)
            next_progress += 6.0 * 3600.0

    raise RuntimeError("Drying threshold was not reached before max_time.")

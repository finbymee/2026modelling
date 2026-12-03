# -*- coding: utf-8 -*-
"""Q4 Jacobi Picard layer (hardened), built on the normalized xi operator.

One bdf2_step = one implicit BE/BDF2 layer with Jacobi-type Picard iteration:
  - properties evaluated from the current iterate (X^m, Theta^m);
  - R(t_{n+1}) is an external scalar input, fixed within the layer;
  - accept only if converged AND state valid (T>0 K, C>0, all finite,
    rho/cp/k/D positive and finite); otherwise raise PicardConvergenceError
    (caller rejects the step and halves dt). No clipping anywhere.

Robin residuals are evaluated in physical r-equivalent measures
(V_r = R^2 V_xi, A_r = R A_xi, dr = R dxi), i.e. the same physical balance
as the frozen Q3 residual diagnostic.
"""
import numpy as np

from fvm_xi import assemble_implicit_system_xi, implicit_rhs_xi
from material_properties import APPENDIX3
from timestepping import bdf_coefficients


class PicardConvergenceError(RuntimeError):
    pass


def validate_physical_state(temperature, moisture, check_finite=False):
    if check_finite and (
        np.any(~np.isfinite(temperature)) or np.any(~np.isfinite(moisture))
    ):
        raise PicardConvergenceError("Physical state contains NaN or Inf.")
    if np.any(temperature <= 0.0):
        raise PicardConvergenceError("Temperature must remain positive in Kelvin.")
    if np.any(moisture <= 0.0):
        raise PicardConvergenceError("Moisture must remain positive.")


def surface_residuals(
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
    xi_grid,
    radius,
    parameters,
    scheme,
    properties=None,
):
    """Surface Robin residuals in physical (r-equivalent) measures."""
    props = properties or APPENDIX3
    a0, a1, a2 = bdf_coefficients(dt, dt_previous, first_step, scheme)
    volume_r = radius**2 * xi_grid.volumes[-1]
    face_area_r = radius * xi_grid.face_factors[-1]
    surface_area_r = radius * xi_grid.surface_factor
    dr = radius * xi_grid.dxi

    capacity_surface = props.nodal_heat_capacity(np.array([moisture_new[-1]]))[0]
    face_conductivity = props.thermal_conductivity(
        np.array([0.5 * (moisture_new[-2] + moisture_new[-1])])
    )[0]
    heat_accumulation = capacity_surface * volume_r * (
        a0 * temperature_new[-1] - a1 * temperature_old[-1] - a2 * temperature_prev[-1]
    ) / dt
    heat_internal = face_area_r * face_conductivity * (
        temperature_new[-2] - temperature_new[-1]
    ) / dr
    heat_environment = surface_area_r * parameters.heat_transfer_coefficient * (
        environment.temperature_kelvin_at(t_next) - temperature_new[-1]
    )
    heat_residual = heat_accumulation - heat_internal - heat_environment

    face_diff = props.diffusivity(
        np.array([0.5 * (moisture_new[-2] + moisture_new[-1])]),
        np.array([0.5 * (temperature_new[-2] + temperature_new[-1])]),
    )[0]
    moisture_accumulation = volume_r * (
        a0 * moisture_new[-1] - a1 * moisture_old[-1] - a2 * moisture_prev[-1]
    ) / dt
    moisture_internal = face_area_r * face_diff * (
        moisture_new[-2] - moisture_new[-1]
    ) / dr
    moisture_environment = surface_area_r * parameters.mass_transfer_coefficient * (
        environment.moisture_at(t_next) - moisture_new[-1]
    )
    moisture_residual = moisture_accumulation - moisture_internal - moisture_environment
    return float(abs(heat_residual)), float(abs(moisture_residual))


def bdf2_step(
    temperature_old,
    moisture_old,
    temperature_previous,
    moisture_previous,
    dt,
    dt_previous,
    first_step,
    t_next,
    environment,
    xi_grid,
    radius,
    parameters,
    config,
    scheme,
    properties=None,
):
    """One accepted implicit layer (BE first step, else variable-step BDF2)."""
    props = properties or APPENDIX3
    a0, a1, a2 = bdf_coefficients(dt, dt_previous, first_step, scheme)
    temperature_m = np.array(temperature_old, dtype=float, copy=True)
    moisture_m = np.array(moisture_old, dtype=float, copy=True)
    validate_physical_state(temperature_m, moisture_m, check_finite=True)

    converged = False
    for iteration in range(1, config.picard_max_iterations + 1):
        try:
            capacity = props.nodal_heat_capacity(moisture_m)
            face_moisture = 0.5 * (moisture_m[:-1] + moisture_m[1:])
            face_temperature = 0.5 * (temperature_m[:-1] + temperature_m[1:])
            face_conductivity = props.thermal_conductivity(face_moisture)
            heat_system = assemble_implicit_system_xi(
                xi_grid,
                radius,
                dt,
                capacity,
                face_conductivity,
                parameters.heat_transfer_coefficient,
                accumulation_coefficient=a0,
            )
            heat_rhs = implicit_rhs_xi(
                temperature_old,
                temperature_previous,
                a1,
                a2,
                heat_system.boundary_rhs_coefficient,
                float(environment.temperature_kelvin_at(t_next)),
            )
            temperature_new = heat_system.solve(heat_rhs)

            face_diffusivity = props.diffusivity(face_moisture, face_temperature)
            moisture_system = assemble_implicit_system_xi(
                xi_grid,
                radius,
                dt,
                1.0,
                face_diffusivity,
                parameters.mass_transfer_coefficient,
                accumulation_coefficient=a0,
            )
            moisture_rhs = implicit_rhs_xi(
                moisture_old,
                moisture_previous,
                a1,
                a2,
                moisture_system.boundary_rhs_coefficient,
                float(environment.moisture_at(t_next)),
            )
            moisture_new = moisture_system.solve(moisture_rhs)
        except (ValueError, FloatingPointError, RuntimeError) as exc:
            raise PicardConvergenceError(
                "Invalid material property or linear solve failure."
            ) from exc

        if np.any(~np.isfinite(temperature_new)) or np.any(~np.isfinite(moisture_new)):
            raise PicardConvergenceError("Picard iterate contains NaN or Inf.")
        validate_physical_state(temperature_new, moisture_new)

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

    heat_residual, moisture_residual = surface_residuals(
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
        xi_grid,
        radius,
        parameters,
        scheme,
        properties=props,
    )
    return temperature_new, moisture_new, iteration, heat_residual, moisture_residual

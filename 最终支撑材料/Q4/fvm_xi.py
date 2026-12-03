# -*- coding: utf-8 -*-
"""Q4 normalized xi-domain FVM assembly for the moving-radius model.

Frozen normalized formulation (Problem4_Numerical_Implementation_Specification
rev2/rev3, section 4). For the moisture equation

    X_t = 1/(R(t)^2 xi) d/dxi[ xi D X_xi ]

the consistent semi-discrete form is

    V_i dX_i/dt = G_{i+1/2}(X_{i+1}-X_i) - G_{i-1/2}(X_i-X_{i-1}),
    G_{i+1/2}  = xi_{i+1/2} D_{i+1/2} / (R(t)^2 dxi).

Surface node (continuous Robin  -D X_xi(1,t) = h_m R(t)(X_N - C_inf)):

    q_s = -(h_m/R(t))(X_N - C_inf).

Heat equation analog (capacity rho*cp multiplies V_i):

    G_T = xi_{i+1/2} k_{i+1/2} / (R(t)^2 dxi),
    q_s,T = -(h/R(t))(Theta_N - T_inf).

Scaling rule: internal conductance ~ 1/R^2, surface transfer ~ 1/R.
The scaled R^2 formulation is NOT used anywhere in production code.

Implementation mirrors Q3/fvm.py structure (banded tridiagonal storage,
solve_banded). All geometric factors carry the same 2*pi convention as Q3 so
that under constant R the assembled systems coincide to roundoff.
"""
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.linalg import solve_banded

from grid_xi import XiGrid


@dataclass(frozen=True)
class ImplicitXiSystem:
    lower: np.ndarray
    diagonal: np.ndarray
    upper: np.ndarray
    boundary_rhs_coefficient: float
    bands: np.ndarray
    radius: float

    @property
    def matrix(self) -> sparse.csr_matrix:
        return sparse.diags(
            diagonals=[self.lower, self.diagonal, self.upper],
            offsets=[-1, 0, 1],
            format="csr",
        )

    def solve(self, rhs):
        return solve_banded((1, 1), self.bands, rhs, check_finite=False)


def assemble_implicit_system_xi(
    xi_grid: XiGrid,
    radius: float,
    dt: float,
    capacity,
    face_diffusivity,
    boundary_transfer_coefficient: float,
    accumulation_coefficient: float = 1.0,
) -> ImplicitXiSystem:
    """Assemble one implicit (BE/BDF2-layer) tridiagonal system on the xi grid.

    Parameters mirror Q3 assemble_implicit_system, with two additions:
    xi_grid replaces the physical-r grid, and radius = R(t_{n+1}) is the
    current physical radius (a scalar, fixed within a Picard layer).

    capacity            : nodal capacity (heat: rho*cp; moisture: 1.0)
    face_diffusivity    : face property (heat: k_{i+1/2}; moisture: D_{i+1/2})
    boundary_transfer_coefficient : physical h (heat) or h_m (moisture);
                          the 1/R scaling of the normalized surface term is
                          applied inside this routine.
    """
    if not np.isfinite(radius) or radius <= 0.0:
        raise ValueError("radius must be positive and finite.")

    n_nodes = xi_grid.n_nodes
    n_intervals = xi_grid.n_intervals
    capacity = np.asarray(capacity, dtype=float)
    face_diffusivity = np.asarray(face_diffusivity, dtype=float)

    if capacity.ndim == 0:
        capacity = np.full(n_nodes, float(capacity))
    if capacity.shape != (n_nodes,) or face_diffusivity.shape != (n_intervals,):
        raise ValueError("Invalid capacity or face_diffusivity shape.")
    if not bool(np.all(np.isfinite(capacity) & (capacity > 0.0))):
        raise ValueError("Matrix capacities must be positive and finite.")
    if not bool(np.all(np.isfinite(face_diffusivity) & (face_diffusivity > 0.0))):
        raise ValueError("Matrix face diffusivities must be positive and finite.")
    if boundary_transfer_coefficient < 0:
        raise ValueError("boundary_transfer_coefficient cannot be negative.")
    if accumulation_coefficient <= 0:
        raise ValueError("accumulation_coefficient must be positive.")

    inv_r2 = 1.0 / (radius * radius)

    # Internal conductance, normalized formulation:
    #   G_{i+1/2} = (2*pi*xi_{i+1/2}) * D_{i+1/2} / (R^2 * dxi)   (~1/R^2)
    face_conductance = (
        xi_grid.face_factors * face_diffusivity * inv_r2 / xi_grid.dxi
    )

    lower = np.zeros(n_nodes - 1)
    diagonal = np.full(n_nodes, float(accumulation_coefficient))
    upper = np.zeros(n_nodes - 1)

    right_coefficients = dt * face_conductance / (
        capacity[:-1] * xi_grid.volumes[:-1]
    )
    left_coefficients = dt * face_conductance / (
        capacity[1:] * xi_grid.volumes[1:]
    )

    upper[:] = -right_coefficients
    lower[:] = -left_coefficients
    diagonal[0] += right_coefficients[0]
    diagonal[1:-1] += left_coefficients[:-1] + right_coefficients[1:]

    # Surface transfer, normalized formulation:
    #   q_s = -(2*pi) * (h_m / R) * (X_N - C_inf)                 (~1/R)
    surface_transfer = (
        xi_grid.surface_factor * boundary_transfer_coefficient / radius
    )
    boundary_coefficient = dt * surface_transfer / (
        capacity[-1] * xi_grid.volumes[-1]
    )
    diagonal[-1] += left_coefficients[-1] + boundary_coefficient

    bands = np.zeros((3, n_nodes), dtype=float)
    bands[0, 1:] = upper
    bands[1, :] = diagonal
    bands[2, :-1] = lower
    return ImplicitXiSystem(
        lower, diagonal, upper, float(boundary_coefficient), bands, float(radius)
    )


def implicit_rhs_xi(
    previous,
    previous_previous,
    a1: float,
    a2: float,
    boundary_rhs_coefficient: float,
    boundary_value: float,
):
    """RHS of one BDF2/BE layer: a1*x^n + a2*x^{n-1} + boundary source.

    boundary_value is the physical environment value (T_inf in K for heat,
    C_inf for moisture); the 1/R scaling already lives in
    boundary_rhs_coefficient produced by assemble_implicit_system_xi.
    """
    rhs = a1 * np.asarray(previous, dtype=float) + a2 * np.asarray(
        previous_previous, dtype=float
    )
    rhs[-1] += boundary_rhs_coefficient * boundary_value
    return rhs

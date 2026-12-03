from dataclasses import dataclass

import numpy as np
from scipy import sparse

from .grid import FVGrid


@dataclass(frozen=True)
class ImplicitFVSystem:
    matrix: sparse.csr_matrix
    boundary_rhs_coefficient: float


def assemble_implicit_system(
    grid: FVGrid,
    dt: float,
    capacity,
    face_diffusivity,
    boundary_transfer_coefficient: float,
) -> ImplicitFVSystem:
    n_nodes = grid.n_nodes
    n_intervals = grid.n_intervals
    capacity = np.asarray(capacity, dtype=float)
    face_diffusivity = np.asarray(face_diffusivity, dtype=float)

    if capacity.ndim == 0:
        capacity = np.full(n_nodes, float(capacity))
    if face_diffusivity.shape != (n_intervals,):
        raise ValueError("face_diffusivity must contain one value for each internal face.")
    if np.any(capacity <= 0) or np.any(face_diffusivity <= 0):
        raise ValueError("capacity and face_diffusivity must be positive.")
    if boundary_transfer_coefficient < 0:
        raise ValueError("boundary_transfer_coefficient cannot be negative.")

    lower = np.zeros(n_nodes - 1)
    diagonal = np.ones(n_nodes)
    upper = np.zeros(n_nodes - 1)

    g_right = dt * grid.face_areas[0] * face_diffusivity[0] / (capacity[0] * grid.volumes[0] * grid.dr)
    diagonal[0] += g_right
    upper[0] -= g_right

    for i in range(1, n_intervals):
        g_left = dt * grid.face_areas[i - 1] * face_diffusivity[i - 1] / (
            capacity[i] * grid.volumes[i] * grid.dr
        )
        g_right = dt * grid.face_areas[i] * face_diffusivity[i] / (
            capacity[i] * grid.volumes[i] * grid.dr
        )
        lower[i - 1] -= g_left
        diagonal[i] += g_left + g_right
        upper[i] -= g_right

    g_left = dt * grid.face_areas[-1] * face_diffusivity[-1] / (
        capacity[-1] * grid.volumes[-1] * grid.dr
    )
    boundary_coefficient = dt * grid.surface_area * boundary_transfer_coefficient / (
        capacity[-1] * grid.volumes[-1]
    )
    lower[-1] -= g_left
    diagonal[-1] += g_left + boundary_coefficient

    matrix = sparse.diags(
        diagonals=[lower, diagonal, upper],
        offsets=[-1, 0, 1],
        shape=(n_nodes, n_nodes),
        format="csr",
    )
    return ImplicitFVSystem(matrix=matrix, boundary_rhs_coefficient=float(boundary_coefficient))


def implicit_rhs(previous, boundary_rhs_coefficient: float, boundary_value: float):
    rhs = np.array(previous, dtype=float, copy=True)
    rhs[-1] += boundary_rhs_coefficient * boundary_value
    return rhs

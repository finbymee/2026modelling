from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.linalg import solve_banded

from grid import FVGrid


@dataclass(frozen=True)
class ImplicitFVSystem:
    lower: np.ndarray
    diagonal: np.ndarray
    upper: np.ndarray
    boundary_rhs_coefficient: float
    bands: np.ndarray

    @property
    def matrix(self) -> sparse.csr_matrix:
        return sparse.diags(
            diagonals=[self.lower, self.diagonal, self.upper],
            offsets=[-1, 0, 1],
            format="csr",
        )

    def solve(self, rhs):
        return solve_banded((1, 1), self.bands, rhs, check_finite=False)




def bdf_coefficients(dt: float, dt_previous: float, first_step: bool, scheme: str = "bdf2"):
    if first_step or scheme.lower() == "be":
        return 1.0, 1.0, 0.0
    if dt <= 0 or dt_previous <= 0:
        raise ValueError("BDF2 time steps must be positive.")
    omega = dt / dt_previous
    a0 = (1.0 + 2.0 * omega) / (1.0 + omega)
    a1 = 1.0 + omega
    a2 = -(omega**2) / (1.0 + omega)
    return a0, a1, a2


def assemble_implicit_system(
    grid: FVGrid,
    dt: float,
    capacity,
    face_diffusivity,
    boundary_transfer_coefficient: float,
    accumulation_coefficient: float = 1.0,
) -> ImplicitFVSystem:

    n_nodes = grid.n_nodes
    n_intervals = grid.n_intervals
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
    lower = np.zeros(n_nodes - 1)
    diagonal = np.full(n_nodes, float(accumulation_coefficient))
    upper = np.zeros(n_nodes - 1)


    right_coefficients = dt * grid.face_areas * face_diffusivity / (
        capacity[:-1] * grid.volumes[:-1] * grid.dr
    )
    left_coefficients = dt * grid.face_areas * face_diffusivity / (
        capacity[1:] * grid.volumes[1:] * grid.dr
    )


    upper[:] = -right_coefficients
    lower[:] = -left_coefficients
    diagonal[0] += right_coefficients[0]
    diagonal[1:-1] += left_coefficients[:-1] + right_coefficients[1:]

    boundary_coefficient = dt * grid.surface_area * boundary_transfer_coefficient / (
        capacity[-1] * grid.volumes[-1]
    )
    diagonal[-1] += left_coefficients[-1] + boundary_coefficient


    bands = np.zeros((3, n_nodes), dtype=float)
    bands[0, 1:] = upper
    bands[1, :] = diagonal
    bands[2, :-1] = lower
    return ImplicitFVSystem(lower, diagonal, upper, float(boundary_coefficient), bands)




def implicit_rhs(
    previous,
    previous_previous,
    a1: float,
    a2: float,
    boundary_rhs_coefficient: float,
    boundary_value: float,
):
    rhs = a1 * np.asarray(previous, dtype=float) + a2 * np.asarray(previous_previous, dtype=float)
    rhs[-1] += boundary_rhs_coefficient * boundary_value
    return rhs


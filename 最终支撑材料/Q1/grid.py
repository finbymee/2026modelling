from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class FVGrid:
    nodes: np.ndarray
    dr: float
    face_radii: np.ndarray
    face_areas: np.ndarray
    volumes: np.ndarray
    surface_area: float

    @property
    def n_intervals(self) -> int:
        return len(self.nodes) - 1

    @property
    def n_nodes(self) -> int:
        return len(self.nodes)

    @property
    def radius(self) -> float:
        return float(self.nodes[-1])


def create_grid(radius: float, dr: float) -> FVGrid:
    if radius <= 0:
        raise ValueError("radius must be positive.")
    if dr <= 0:
        raise ValueError("dr must be positive.")

    n_float = radius / dr
    n = int(round(n_float))
    if n < 1 or not np.isclose(n_float, n, rtol=0.0, atol=1.0e-12):
        raise ValueError("radius / dr must be an integer so that output nodes align with the grid.")

    nodes = np.linspace(0.0, radius, n + 1)
    actual_dr = float(nodes[1] - nodes[0])

    face_radii = 0.5 * (nodes[:-1] + nodes[1:])
    face_areas = 2.0 * np.pi * face_radii

    left = np.maximum(nodes - 0.5 * actual_dr, 0.0)
    right = np.minimum(nodes + 0.5 * actual_dr, radius)
    volumes = np.pi * (right**2 - left**2)

    return FVGrid(
        nodes=nodes,
        dr=actual_dr,
        face_radii=face_radii,
        face_areas=face_areas,
        volumes=volumes,
        surface_area=2.0 * np.pi * radius,
    )

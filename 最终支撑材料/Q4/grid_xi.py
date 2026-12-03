# -*- coding: utf-8 -*-
"""Q4 fixed-xi node-centered FVM grid (normalized moving-radius formulation).

The computational domain is fixed: xi in [0, 1], uniform nodes xi_i = i/N.
Physical positions are r_i(t) = xi_i * R(t) and are used ONLY for output and
diagnostics; they never enter the discretization.

Geometric measures follow exactly the same convention as the Q3 physical-r
grid (Q3/grid.py) with r replaced by xi, so that under constant R the
identities  R^2 V^xi = V^r, R^2 G^xi = g^r, R^2 q_s^xi = q_s^r  hold to
floating-point roundoff (verified by test_operator_regression.py):

  face factor   A_{i+1/2} = 2*pi*xi_{i+1/2}          (Q3: 2*pi*r_face)
  volume        V_i       = pi(xi_right^2-xi_left^2) (Q3: pi(r_right^2-r_left^2))
                          = 2*pi * integral_{cell i} xi dxi
  surface       A_1       = 2*pi                      (Q3: 2*pi*R)

The center inner face sits at xi = 0 with face factor 0, so symmetry is
realized naturally and 1/xi is never evaluated at xi = 0.
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class XiGrid:
    nodes: np.ndarray          # xi_i, i = 0..N
    dxi: float                 # 1/N
    face_xi: np.ndarray        # xi_{i+1/2}, length N
    face_factors: np.ndarray   # 2*pi*xi_{i+1/2}, length N
    volumes: np.ndarray        # pi(xi_right^2 - xi_left^2), length N+1
    surface_factor: float      # 2*pi (face factor at xi = 1)

    @property
    def n_intervals(self) -> int:
        return len(self.nodes) - 1

    @property
    def n_nodes(self) -> int:
        return len(self.nodes)

    def physical_radii(self, radius: float) -> np.ndarray:
        """r_i = xi_i * R; output/diagnostic use only."""
        if not np.isfinite(radius) or radius <= 0.0:
            raise ValueError("radius must be positive and finite.")
        return float(radius) * self.nodes


def create_xi_grid(n_intervals: int) -> XiGrid:
    if int(n_intervals) != n_intervals or int(n_intervals) < 1:
        raise ValueError("n_intervals must be a positive integer.")
    n = int(n_intervals)
    nodes = np.linspace(0.0, 1.0, n + 1)
    dxi = float(nodes[1] - nodes[0])
    face_xi = 0.5 * (nodes[:-1] + nodes[1:])
    face_factors = 2.0 * np.pi * face_xi
    left = np.maximum(nodes - 0.5 * dxi, 0.0)
    right = np.minimum(nodes + 0.5 * dxi, 1.0)
    volumes = np.pi * (right**2 - left**2)
    return XiGrid(
        nodes=nodes,
        dxi=dxi,
        face_xi=face_xi,
        face_factors=face_factors,
        volumes=volumes,
        surface_factor=2.0 * np.pi,
    )

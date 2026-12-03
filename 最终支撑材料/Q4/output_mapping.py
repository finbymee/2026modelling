# -*- coding: utf-8 -*-
"""Q4 dynamic output mapping for moving-radius diagnostics.

Fixed physical positions r_j are valid only while r_j <= R(t). Values are
linearly interpolated on the xi field at xi_j = r_j/R(t). Positions outside
the current body return NaN (never extrapolated, never filled).
"""
import numpy as np


def interpolate_at_physical_radii(xi_nodes, field, radius, target_radii_m):
    xi_nodes = np.asarray(xi_nodes, dtype=float)
    field = np.asarray(field, dtype=float)
    if xi_nodes.shape != field.shape:
        raise ValueError("xi_nodes and field must have the same shape.")
    if not np.isfinite(radius) or radius <= 0.0:
        raise ValueError("radius must be positive and finite.")
    out = np.full(len(target_radii_m), np.nan)
    for j, rj in enumerate(target_radii_m):
        rj = float(rj)
        if rj < 0.0:
            raise ValueError("target radius cannot be negative.")
        if rj <= radius * (1.0 + 1.0e-15):
            x = min(rj / radius, 1.0)
            out[j] = float(np.interp(x, xi_nodes, field))
    return out

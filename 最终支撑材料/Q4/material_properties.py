# -*- coding: utf-8 -*-
"""Q4 material properties — Appendix 3 (Gate 2 / Mode A only).

    rho(C) = 650 + 128 C                 [kg/m^3]
    cp(C)  = 1450 + 2736 C/(C+1)         [J/(kg K)]
    k(C)   = 0.21 + 0.38 C/(C+1)         [W/(m K)]
    D(C,T) = 2.4e-3 exp(-0.45/C) exp(-3850/T)   [m^2/s], T in Kelvin

Appendix 4 (Case D) is provided below as a selectable PropertySet; Appendix 3
remains the default so Gate-2 validated paths are numerically unchanged.
"""
from dataclasses import dataclass

import numpy as np


def density(c):
    value = 650.0 + 128.0 * np.asarray(c, dtype=float)
    _validate(value, "density")
    return value


def specific_heat(c):
    c = np.asarray(c, dtype=float)
    value = 1450.0 + 2736.0 * c / (c + 1.0)
    _validate(value, "specific_heat")
    return value


def thermal_conductivity(c):
    c = np.asarray(c, dtype=float)
    value = 0.21 + 0.38 * c / (c + 1.0)
    _validate(value, "thermal_conductivity")
    return value


def diffusivity(c, temperature_k):
    c = np.asarray(c, dtype=float)
    temperature_k = np.asarray(temperature_k, dtype=float)
    if np.any(temperature_k <= 0.0):
        raise ValueError("Diffusivity requires positive Kelvin temperature.")
    value = 2.4e-3 * np.exp(-0.45 / c) * np.exp(-3850.0 / temperature_k)
    _validate(value, "diffusivity")
    return value


def nodal_heat_capacity(c):
    c = np.asarray(c, dtype=float)
    rho = 650.0 + 128.0 * c
    cp = 1450.0 + 2736.0 * c / (c + 1.0)
    value = rho * cp
    if not bool(np.all(
        np.isfinite(rho) & (rho > 0.0)
        & np.isfinite(cp) & (cp > 0.0)
        & np.isfinite(value) & (value > 0.0)
    )):
        raise ValueError("nodal_heat_capacity must be positive and finite.")
    return value


def validate_state(c, temperature_k) -> None:
    c = np.asarray(c, dtype=float)
    temperature_k = np.asarray(temperature_k, dtype=float)
    if np.any(~np.isfinite(c)) or np.any(~np.isfinite(temperature_k)):
        raise FloatingPointError("State contains NaN or Inf.")
    if np.any(c <= 0.0):
        raise ValueError("Moisture concentration must be positive.")
    if np.any(temperature_k <= 0.0):
        raise ValueError("Temperature must be positive in Kelvin.")
    density(c)
    specific_heat(c)
    thermal_conductivity(c)
    diffusivity(c, temperature_k)


def material_ranges(c, temperature_k) -> dict:
    rho = density(c)
    cp = specific_heat(c)
    k = thermal_conductivity(c)
    d = diffusivity(c, temperature_k)
    return {
        "rho_min": float(np.min(rho)),
        "rho_max": float(np.max(rho)),
        "cp_min": float(np.min(cp)),
        "cp_max": float(np.max(cp)),
        "k_min": float(np.min(k)),
        "k_max": float(np.max(k)),
        "D_min": float(np.min(d)),
        "D_max": float(np.max(d)),
    }


def _validate(value, name: str) -> None:
    value = np.asarray(value, dtype=float)
    if not bool(np.all(np.isfinite(value) & (value > 0.0))):
        raise ValueError(f"{name} must be positive and finite.")


# ---------------------------------------------------------------------------
# Appendix 4 (Problem 4 physical runs; Case D uses these)
# ---------------------------------------------------------------------------
# rho(C) = 760 + 90 C                 [kg/m^3]
# cp(C)  = 1850 + 2150 C/(C+1)        [J/(kg K)]
# k(C)   = 0.12 + 0.20 C/(C+1)        [W/(m K)]
# D(C,T) = 4.2e-4 exp(-0.30/C) exp(-3850/T)   [m^2/s], T in Kelvin


def density_app4(c):
    value = 760.0 + 90.0 * np.asarray(c, dtype=float)
    _validate(value, "density_app4")
    return value


def specific_heat_app4(c):
    c = np.asarray(c, dtype=float)
    value = 1850.0 + 2150.0 * c / (c + 1.0)
    _validate(value, "specific_heat_app4")
    return value


def thermal_conductivity_app4(c):
    c = np.asarray(c, dtype=float)
    value = 0.12 + 0.20 * c / (c + 1.0)
    _validate(value, "thermal_conductivity_app4")
    return value


def diffusivity_app4(c, temperature_k):
    c = np.asarray(c, dtype=float)
    temperature_k = np.asarray(temperature_k, dtype=float)
    if np.any(temperature_k <= 0.0):
        raise ValueError("Diffusivity requires positive Kelvin temperature.")
    value = 4.2e-4 * np.exp(-0.30 / c) * np.exp(-3850.0 / temperature_k)
    _validate(value, "diffusivity_app4")
    return value


def nodal_heat_capacity_app4(c):
    c = np.asarray(c, dtype=float)
    rho = 760.0 + 90.0 * c
    cp = 1850.0 + 2150.0 * c / (c + 1.0)
    value = rho * cp
    if not bool(np.all(
        np.isfinite(rho) & (rho > 0.0)
        & np.isfinite(cp) & (cp > 0.0)
        & np.isfinite(value) & (value > 0.0)
    )):
        raise ValueError("nodal_heat_capacity_app4 must be positive and finite.")
    return value


def material_ranges_app4(c, temperature_k) -> dict:
    rho = density_app4(c)
    cp = specific_heat_app4(c)
    k = thermal_conductivity_app4(c)
    d = diffusivity_app4(c, temperature_k)
    return {
        "rho_min": float(np.min(rho)),
        "rho_max": float(np.max(rho)),
        "cp_min": float(np.min(cp)),
        "cp_max": float(np.max(cp)),
        "k_min": float(np.min(k)),
        "k_max": float(np.max(k)),
        "D_min": float(np.min(d)),
        "D_max": float(np.max(d)),
    }


@dataclass(frozen=True)
class PropertySet:
    """Callable bundle for one appendix's empirical property model."""

    name: str
    density: object
    specific_heat: object
    thermal_conductivity: object
    diffusivity: object
    nodal_heat_capacity: object
    material_ranges: object


APPENDIX3 = PropertySet(
    "appendix3",
    density,
    specific_heat,
    thermal_conductivity,
    diffusivity,
    nodal_heat_capacity,
    material_ranges,
)
APPENDIX4 = PropertySet(
    "appendix4",
    density_app4,
    specific_heat_app4,
    thermal_conductivity_app4,
    diffusivity_app4,
    nodal_heat_capacity_app4,
    material_ranges_app4,
)
PROPERTY_SETS = {"appendix3": APPENDIX3, "appendix4": APPENDIX4}


def get_property_set(name: str) -> PropertySet:
    if name not in PROPERTY_SETS:
        raise ValueError(f"unknown property set: {name}")
    return PROPERTY_SETS[name]

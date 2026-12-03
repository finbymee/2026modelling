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



def material_ranges(c, temperature_k) -> dict[str, float]:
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


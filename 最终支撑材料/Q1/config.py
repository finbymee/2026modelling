from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ModelParameters:
    radius: float = 0.020
    length: float = 0.25
    final_time: float = 1800.0
    initial_temperature: float = 28.0
    initial_moisture: float = 2.55
    density: float = 820.0
    specific_heat: float = 2600.0
    thermal_conductivity: float = 0.36
    heat_transfer_coefficient: float = 25.0
    mass_transfer_coefficient: float = 8.0e-7

    @property
    def thermal_capacity(self) -> float:
        return self.density * self.specific_heat

    @property
    def thermal_diffusivity(self) -> float:
        return self.thermal_conductivity / self.thermal_capacity

    @staticmethod
    def moisture_diffusivity(c):
        c = np.asarray(c, dtype=float)
        if np.any(c <= 0.0):
            raise ValueError("Moisture concentration must remain positive in D(C).")
        return 7.0e-9 * np.exp(-0.89 / c)


@dataclass(frozen=True)
class SolverConfig:
    dr: float = 1.0e-3
    dt: float = 1.0
    picard_tolerance: float = 1.0e-8
    picard_max_iterations: int = 100
    max_time_subdivisions: int = 10

    def validate(self) -> None:
        if self.dr <= 0:
            raise ValueError("dr must be positive.")
        if self.dt <= 0:
            raise ValueError("dt must be positive.")
        if self.picard_tolerance <= 0:
            raise ValueError("picard_tolerance must be positive.")
        if self.picard_max_iterations < 1:
            raise ValueError("picard_max_iterations must be at least 1.")
        if self.max_time_subdivisions < 0:
            raise ValueError("max_time_subdivisions cannot be negative.")

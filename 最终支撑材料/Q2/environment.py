from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class EnvironmentData:
    time: np.ndarray
    temperature_celsius: np.ndarray
    moisture: np.ndarray

    def __post_init__(self) -> None:
        time = np.asarray(self.time, dtype=float)
        temperature = np.asarray(self.temperature_celsius, dtype=float)
        moisture = np.asarray(self.moisture, dtype=float)
        if not (len(time) == len(temperature) == len(moisture)) or len(time) < 2:
            raise ValueError("Environment arrays must have equal length >= 2.")
        if np.any(~np.isfinite(time)) or np.any(~np.isfinite(temperature)) or np.any(~np.isfinite(moisture)):
            raise ValueError("Environment data contain NaN or Inf.")
        if np.any(np.diff(time) <= 0.0):
            raise ValueError("Environment time must be strictly increasing.")
        object.__setattr__(self, "time", time)
        object.__setattr__(self, "temperature_celsius", temperature)
        object.__setattr__(self, "moisture", moisture)

    @classmethod
    def from_excel(cls, path: str | Path) -> "EnvironmentData":
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Environment file not found: {path}")
        data = pd.read_excel(path)
        if data.shape[1] < 3:
            raise ValueError("附件1 must contain time, temperature, and moisture columns.")
        values = data.iloc[:, :3].apply(pd.to_numeric, errors="coerce").dropna().to_numpy(float)
        order = np.argsort(values[:, 0])
        return cls(values[order, 0], values[order, 1], values[order, 2])

    def validate_coverage(self, start: float, end: float) -> None:
        if self.time[0] > start or self.time[-1] < end:
            raise ValueError("Environment data do not cover the requested interval; extrapolation is forbidden.")

    def temperature_kelvin_at(self, t):
        return self._interp(t, self.temperature_celsius) + 273.15

    def temperature_celsius_at(self, t):
        return self._interp(t, self.temperature_celsius)

    def moisture_at(self, t):
        return self._interp(t, self.moisture)

    def _interp(self, t, values):
        if np.isscalar(t):
            value = float(t)
            if value < self.time[0] or value > self.time[-1]:
                raise ValueError("Environment interpolation requested outside data range; extrapolation is forbidden.")
            right = int(np.searchsorted(self.time, value))
            if right < len(self.time) and self.time[right] == value:
                return float(values[right])
            if right == 0:
                return float(values[0])
            left = right - 1
            fraction = (value - self.time[left]) / (self.time[right] - self.time[left])
            return float(values[left] + fraction * (values[right] - values[left]))

        t_array = np.asarray(t, dtype=float)
        if np.any(t_array < self.time[0]) or np.any(t_array > self.time[-1]):
            raise ValueError("Environment interpolation requested outside data range; extrapolation is forbidden.")
        return np.interp(t_array, self.time, values)


# -*- coding: utf-8 -*-
"""Q4 environment boundary (attachment 1 + long-term baseline).

Semantics replicate the frozen Q3 environment exactly (independent Q4 copy,
required by project independence):

  0 <= t <= attachment_end : piecewise-linear interpolation of attachment 1
  t > attachment_end       : long-term baseline T_inf = 50 C, C_inf = 0.05
  t < first data time      : error
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class EnvironmentData:
    time: np.ndarray
    temperature_celsius: np.ndarray
    moisture: np.ndarray
    long_temperature_celsius: float = 50.0
    long_moisture: float = 0.05
    transition_width: float = 0.0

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
        if self.transition_width < 0:
            raise ValueError("transition_width cannot be negative.")
        object.__setattr__(self, "time", time)
        object.__setattr__(self, "temperature_celsius", temperature)
        object.__setattr__(self, "moisture", moisture)

    @classmethod
    def from_excel(
        cls,
        path,
        long_temperature_celsius: float = 50.0,
        long_moisture: float = 0.05,
        transition_width: float = 0.0,
    ) -> "EnvironmentData":
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Environment file not found: {path}")
        data = pd.read_excel(path)
        if data.shape[1] < 3:
            raise ValueError("附件1 must contain time, temperature, and moisture columns.")
        values = data.iloc[:, :3].apply(pd.to_numeric, errors="coerce").dropna().to_numpy(float)
        order = np.argsort(values[:, 0])
        return cls(
            values[order, 0],
            values[order, 1],
            values[order, 2],
            long_temperature_celsius,
            long_moisture,
            transition_width,
        )

    @property
    def attachment_end_time(self) -> float:
        return float(self.time[-1])

    def validate_coverage(self, start: float, end: float) -> None:
        if self.time[0] > start or self.time[-1] < min(end, self.attachment_end_time):
            raise ValueError("Environment data do not cover the requested attachment interval.")

    def tail_average(self, start_time: float):
        mask = self.time >= start_time
        if not np.any(mask):
            raise ValueError("No environment data at or after start_time.")
        return (
            float(np.mean(self.temperature_celsius[mask])),
            float(np.mean(self.moisture[mask])),
        )

    def temperature_celsius_at(self, t):
        return self._interp_or_long(t, self.temperature_celsius, self.long_temperature_celsius)

    def temperature_kelvin_at(self, t):
        return self.temperature_celsius_at(t) + 273.15

    def moisture_at(self, t):
        return self._interp_or_long(t, self.moisture, self.long_moisture)

    def _interp_or_long(self, t, values, long_value: float):
        if np.isscalar(t):
            value = float(t)
            if value < self.time[0]:
                raise ValueError("Environment time cannot be negative.")
            if value <= self.time[-1]:
                return self._linear(value, values)
            if self.transition_width > 0 and value <= self.time[-1] + self.transition_width:
                fraction = (value - self.time[-1]) / self.transition_width
                return float(values[-1] + fraction * (long_value - values[-1]))
            return float(long_value)
        return np.array([self._interp_or_long(float(x), values, long_value) for x in t], dtype=float)

    def _linear(self, value: float, values):
        right = int(np.searchsorted(self.time, value))
        if right < len(self.time) and self.time[right] == value:
            return float(values[right])
        if right == 0:
            return float(values[0])
        left = right - 1
        fraction = (value - self.time[left]) / (self.time[right] - self.time[left])
        return float(values[left] + fraction * (values[right] - values[left]))

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class EnvironmentData:
    time: np.ndarray
    temperature: np.ndarray
    moisture: np.ndarray

    def __post_init__(self) -> None:
        time = np.asarray(self.time, dtype=float)
        temperature = np.asarray(self.temperature, dtype=float)
        moisture = np.asarray(self.moisture, dtype=float)
        if not (len(time) == len(temperature) == len(moisture)):
            raise ValueError("Environment arrays must have equal lengths.")
        if len(time) < 2:
            raise ValueError("At least two environment samples are required.")
        if np.any(~np.isfinite(time)) or np.any(~np.isfinite(temperature)) or np.any(~np.isfinite(moisture)):
            raise ValueError("Environment data contain non-finite values.")
        if np.any(np.diff(time) <= 0):
            raise ValueError("Environment time must be strictly increasing.")
        object.__setattr__(self, "time", time)
        object.__setattr__(self, "temperature", temperature)
        object.__setattr__(self, "moisture", moisture)

    @classmethod
    def from_excel(cls, path: str | Path) -> "EnvironmentData":
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Environment file not found: {path}")
        data = pd.read_excel(path)
        if data.shape[1] < 3:
            raise ValueError("Environment Excel file must contain time, temperature, and moisture columns.")
        values = data.iloc[:, :3].apply(pd.to_numeric, errors="coerce").dropna().to_numpy(dtype=float)
        order = np.argsort(values[:, 0])
        return cls(values[order, 0], values[order, 1], values[order, 2])

    def validate_coverage(self, start: float, end: float) -> None:
        if self.time[0] > start or self.time[-1] < end:
            raise ValueError("Environment data do not cover the requested time interval.")

    def temperature_at(self, t):
        return np.interp(t, self.time, self.temperature)

    def moisture_at(self, t):
        return np.interp(t, self.time, self.moisture)

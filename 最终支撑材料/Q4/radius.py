# -*- coding: utf-8 -*-
"""Q4 radius provider (attachment 2).

Attachment 2 audit (validated at load time):
  145 points, t = 0 .. 259200 s (72 h), uniform 1800 s sampling,
  R(0) = 2.000 cm, R(72 h) = 1.198 cm, non-increasing throughout.

Production interpolation: piecewise linear (cm -> m at load).
Beyond the attachment range the hold-last rule applies
(R = R_last = 0.01198 m) and is explicitly logged on first activation.
No polynomial extrapolation. No dR/dt anywhere: the material-coordinate
formulation does not require it.
"""
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import openpyxl


@dataclass
class RadiusData:
    time: np.ndarray          # seconds, strictly increasing
    radius_m: np.ndarray      # metres, positive, non-increasing
    source: str = ""
    interpolation: str = "linear"   # "linear" (production) or "pchip" (sensitivity only)
    hold_last_triggered: bool = field(default=False, init=False)
    _pchip: object = field(default=None, repr=False, compare=False)

    @classmethod
    def from_excel(cls, path, interpolation: str = "linear") -> "RadiusData":
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Radius file not found: {path}")
        wb = openpyxl.load_workbook(path, read_only=True)
        ws = wb[wb.sheetnames[0]]
        rows = list(ws.iter_rows(values_only=True))
        wb.close()
        data = [
            (float(r[0]), float(r[1]))
            for r in rows[1:]
            if r[0] is not None and r[1] is not None
        ]
        if len(data) < 2:
            raise ValueError("attachment 2 must contain at least two data rows.")
        time = np.array([d[0] for d in data], dtype=float)
        radius_m = np.array([d[1] for d in data], dtype=float) * 0.01  # cm -> m

        if np.any(~np.isfinite(time)) or np.any(~np.isfinite(radius_m)):
            raise ValueError("attachment 2 contains NaN or Inf.")
        if np.any(np.diff(time) <= 0.0):
            raise ValueError("attachment 2 time must be strictly increasing.")
        if np.any(radius_m <= 0.0):
            raise ValueError("attachment 2 radius must be positive.")
        if np.any(np.diff(radius_m) > 1.0e-12):
            raise ValueError("attachment 2 radius must be non-increasing.")
        if abs(radius_m[0] - 0.020) > 1.0e-12:
            raise ValueError("attachment 2 R(0) must be 0.020 m.")
        if interpolation not in {"linear", "pchip"}:
            raise ValueError("interpolation must be 'linear' or 'pchip'.")
        obj = cls(time=time, radius_m=radius_m, source=str(path), interpolation=interpolation)
        if interpolation == "pchip":
            from scipy.interpolate import PchipInterpolator

            obj._pchip = PchipInterpolator(time, radius_m, extrapolate=False)
        return obj

    @property
    def t_end(self) -> float:
        return float(self.time[-1])

    @property
    def r_last(self) -> float:
        return float(self.radius_m[-1])

    def radius_at(self, t):
        """R(t) in metres. Scalar fast path; accepts arrays."""
        if np.isscalar(t):
            return self._radius_scalar(float(t))
        return np.array([self._radius_scalar(float(x)) for x in t], dtype=float)

    def _radius_scalar(self, value: float) -> float:
        if value < self.time[0]:
            raise ValueError("radius time cannot be negative.")
        if value <= self.time[-1]:
            if self._pchip is not None:
                return float(self._pchip(value))
            right = int(np.searchsorted(self.time, value))
            if right < len(self.time) and self.time[right] == value:
                return float(self.radius_m[right])
            if right == 0:
                return float(self.radius_m[0])
            left = right - 1
            weight = (value - self.time[left]) / (self.time[right] - self.time[left])
            return float(
                self.radius_m[left] + weight * (self.radius_m[right] - self.radius_m[left])
            )
        if not self.hold_last_triggered:
            self.hold_last_triggered = True
            print(
                f"[radius.py] HOLD-LAST ACTIVATED: t={value} s exceeds attachment-2 range "
                f"({self.time[-1]} s); R(t)=R_last={self.radius_m[-1]} m from here on.",
                flush=True,
            )
        return float(self.radius_m[-1])

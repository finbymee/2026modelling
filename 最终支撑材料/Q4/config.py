# -*- coding: utf-8 -*-
"""Q4 configuration — Gate 2 (Mode A: Q3-equivalence regression).

Mode A freezes: constant radius R = 0.020 m, Appendix 3 properties, and the
frozen Q3 production discretization (N=1600, dt = 0.0625 s for t<600 s then
5 s, variable-step BDF2 with BE first step, Jacobi Picard 1e-7 K / 1e-8).
Moving R(t) (attachment 2) and Appendix 4 are NOT enabled in this mode.
"""
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ModelParameters:
    radius: float = 0.020
    length: float = 0.25
    initial_temperature_k: float = 301.15
    initial_moisture: float = 2.55
    heat_transfer_coefficient: float = 25.0
    mass_transfer_coefficient: float = 8.0e-7
    threshold_moisture: float = 0.15
    attachment_end_time: float = 14400.0
    long_temperature_c: float = 50.0
    long_moisture: float = 0.05
    max_time: float = 120.0 * 3600.0


@dataclass(frozen=True)
class SolverConfig:
    n_intervals: int = 1600
    early_dt: float = 0.0625
    early_end: float = 600.0
    late_dt: float = 5.0
    output_dt: float = 60.0
    paper_output_dt: float = 6.0 * 3600.0
    picard_tolerance_temperature: float = 1.0e-7
    picard_tolerance_moisture: float = 1.0e-8
    picard_max_iterations: int = 100
    max_time_subdivisions: int = 12
    argmax_plateau_tolerance: float = 1.0e-10
    event_target_width: float = 1.0
    event_refinement_width: float = 0.01
    be_restart_at_early_end: bool = False

    def validate(self) -> None:
        positive = {
            "n_intervals": self.n_intervals,
            "early_dt": self.early_dt,
            "early_end": self.early_end,
            "late_dt": self.late_dt,
            "output_dt": self.output_dt,
            "paper_output_dt": self.paper_output_dt,
            "picard_tolerance_temperature": self.picard_tolerance_temperature,
            "picard_tolerance_moisture": self.picard_tolerance_moisture,
            "argmax_plateau_tolerance": self.argmax_plateau_tolerance,
            "event_target_width": self.event_target_width,
            "event_refinement_width": self.event_refinement_width,
        }
        for name, value in positive.items():
            if value <= 0:
                raise ValueError(f"{name} must be positive.")
        if self.picard_max_iterations < 1:
            raise ValueError("picard_max_iterations must be at least 1.")
        if self.max_time_subdivisions < 0:
            raise ValueError("max_time_subdivisions cannot be negative.")
        if self.early_end % self.early_dt != 0:
            raise ValueError("early_end must align with early_dt.")
        if self.output_dt % self.late_dt != 0:
            raise ValueError("output_dt must align with late_dt.")
        if self.event_refinement_width > self.event_target_width:
            raise ValueError("event_refinement_width cannot exceed event_target_width.")


def constant_radius(t, radius: float = 0.020) -> float:
    """Gate-2 constant-radius provider. Moving R(t) is disabled in Mode A.

    Accepts a scalar time and returns the constant radius (metres).
    """
    return float(radius)


Q4_ROOT = Path(__file__).resolve().parent
WORKSPACE_ROOT = Q4_ROOT.parent
ATTACHMENT1_FILE = WORKSPACE_ROOT / "附件" / "附件1.xlsx"
ATTACHMENT2_FILE = WORKSPACE_ROOT / "附件" / "附件2.xlsx"

# Frozen Q3 reference data (read-only regression reference, never imported as code)
Q3_RESULT_FILE = WORKSPACE_ROOT / "Q3" / "result3.xlsx"
Q3_VALIDATION_REPORT = WORKSPACE_ROOT / "Q3" / "output" / "validation_report.json"
Q3_REFERENCE_TD_SECONDS = 206904.53125

GATE1_AUDIT_FILE = Q4_ROOT / "gate1_metric_audit.json"
GATE2_REPORT_FILE = Q4_ROOT / "q3_equivalence_report.json"
GATE2_SUMMARY_FILE = Q4_ROOT / "q3_equivalence_summary.txt"

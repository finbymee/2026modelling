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


PRODUCTION_N = 1600
EARLY_DT = 0.0625
EARLY_END = 600.0
LATE_DT = 5.0


@dataclass(frozen=True)
class ProjectPaths:
    root: Path = Path(__file__).resolve().parent
    data_file: Path = root / "data" / "附件1.xlsx"
    output_dir: Path = root / "output"
    figures_dir: Path = output_dir / "figures"
    result_file: Path = output_dir / "result3.xlsx"
    hardened_result_file: Path = output_dir / "result3_hardened.xlsx"
    before_hardening_file: Path = output_dir / "result3_before_hardening.xlsx"
    validation_report_file: Path = output_dir / "validation_report.json"
    numerical_summary_file: Path = output_dir / "numerical_summary.txt"
    paper_table_file: Path = output_dir / "paper_table5.csv"

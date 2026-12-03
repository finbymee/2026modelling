from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ModelParameters:
    radius: float = 0.020
    length: float = 0.25
    final_time: float = 10800.0
    initial_temperature_k: float = 301.15
    initial_moisture: float = 2.55
    heat_transfer_coefficient: float = 25.0
    mass_transfer_coefficient: float = 8.0e-7


@dataclass(frozen=True)
class SolverConfig:
    dr: float = 6.25e-5
    dt: float = 0.125

    output_dr: float = 1.0e-3
    output_dt: float = 1.0
    picard_tolerance_temperature: float = 1.0e-7
    picard_tolerance_moisture: float = 1.0e-8
    picard_max_iterations: int = 100
    max_time_subdivisions: int = 10
    validation_temperature_tolerance: float = 5.0e-4
    validation_moisture_tolerance: float = 5.0e-4


    def validate(self) -> None:
        positive = {
            "dr": self.dr,
            "dt": self.dt,
            "output_dr": self.output_dr,
            "output_dt": self.output_dt,
            "picard_tolerance_temperature": self.picard_tolerance_temperature,
            "picard_tolerance_moisture": self.picard_tolerance_moisture,
            "validation_temperature_tolerance": self.validation_temperature_tolerance,
            "validation_moisture_tolerance": self.validation_moisture_tolerance,

        }
        for name, value in positive.items():
            if value <= 0:
                raise ValueError(f"{name} must be positive.")
        if self.picard_max_iterations < 1:
            raise ValueError("picard_max_iterations must be at least 1.")
        if self.max_time_subdivisions < 0:
            raise ValueError("max_time_subdivisions cannot be negative.")


@dataclass(frozen=True)
class ProjectPaths:
    root: Path = Path(__file__).resolve().parent
    data_file: Path = root / "data" / "附件1.xlsx"
    output_dir: Path = root / "output"
    figures_dir: Path = output_dir / "figures"
    result_file: Path = output_dir / "result2.xlsx"
    validation_report_file: Path = output_dir / "validation_report.json"
    numerical_summary_file: Path = output_dir / "numerical_summary.txt"
    paper_tables_file: Path = output_dir / "paper_tables.csv"


REFERENCE_TIMES = (1.0, 1800.0, 10800.0)
GRID_CASES = (2.5e-4, 1.25e-4, 6.25e-5)
TIME_CASES = (0.25, 0.125)

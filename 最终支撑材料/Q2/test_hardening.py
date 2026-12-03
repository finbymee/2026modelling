import tempfile
import unittest
from pathlib import Path

import numpy as np
from openpyxl import load_workbook

from config import ModelParameters, ProjectPaths, SolverConfig
from coupled_solver import PicardConvergenceError, PicardInfo, _adaptive_picard_step, _picard_step, solve_coupled
from environment import EnvironmentData
from grid import create_grid
from material_properties import validate_state
from output_writer import subsample_result
from validation import run_validation


class HardeningIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.paths = ProjectPaths()
        cls.environment = EnvironmentData.from_excel(cls.paths.data_file)
        cls.parameters = ModelParameters()
        cls.production_config = SolverConfig()
        cls.production = solve_coupled(
            cls.environment,
            cls.parameters,
            cls.production_config,
            verbose=False,
        )

    def test_production_run_matches_saved_result2(self):
        sampled = subsample_result(
            self.production,
            self.production.config.output_dt,
            self.production.config.output_dr,
        )
        workbook = load_workbook(self.paths.result_file, read_only=False, data_only=True)

        differences = {"temperature": 0.0, "moisture": 0.0}
        changed_cells = 0
        for variable, sheet_name, computed in [
            ("temperature", "温度", sampled.temperature - 273.15),
            ("moisture", "水分浓度", sampled.moisture),
        ]:
            sheet = workbook[sheet_name]
            for row in range(2, sheet.max_row + 1):
                for column in range(2, sheet.max_column + 1):
                    expected = float(sheet.cell(row, column).value)
                    actual = float(computed[row - 2, column - 2])
                    differences[variable] = max(differences[variable], abs(actual - expected))
                    if f"{actual:.4f}" != f"{expected:.4f}":
                        changed_cells += 1
        workbook.close()
        self.assertEqual(changed_cells, 0)
        self.assertLessEqual(differences["temperature"], 5.0e-5)
        self.assertLessEqual(differences["moisture"], 5.0e-5)

    def test_forced_picard_failure_is_not_silently_accepted(self):
        config = SolverConfig(
            dr=1.0e-3,
            dt=0.25,
            picard_tolerance_temperature=1.0e-14,
            picard_tolerance_moisture=1.0e-14,
            picard_max_iterations=1,
            max_time_subdivisions=1,
        )
        with self.assertRaises(PicardConvergenceError):
            solve_coupled(
                self.environment,
                ModelParameters(final_time=0.25),
                config,
                verbose=False,
            )

    def test_negative_moisture_state_is_rejected(self):
        with self.assertRaises(ValueError):
            validate_state(np.array([-1.0e-3]), np.array([301.15]))

        grid = create_grid(0.02, 0.001)
        config = SolverConfig(dr=0.001, dt=0.25, max_time_subdivisions=0)
        with self.assertRaises(PicardConvergenceError):
            _picard_step(
                temperature_old=np.full(grid.n_nodes, 301.15),
                moisture_old=np.full(grid.n_nodes, -1.0e-3),
                t_start=0.0,
                dt=0.25,
                environment=self.environment,
                grid=grid,
                parameters=self.parameters,
                config=config,
            )

    def test_nonpositive_kelvin_is_rejected(self):
        with self.assertRaises(ValueError):
            validate_state(np.array([1.0]), np.array([0.0]))

        grid = create_grid(0.02, 0.001)
        config = SolverConfig(dr=0.001, dt=0.25, max_time_subdivisions=0)
        with self.assertRaises(PicardConvergenceError):
            _picard_step(
                temperature_old=np.zeros(grid.n_nodes),
                moisture_old=np.full(grid.n_nodes, 2.55),
                t_start=0.0,
                dt=0.25,
                environment=self.environment,
                grid=grid,
                parameters=self.parameters,
                config=config,
            )

    def test_adaptive_statistics_are_substep_based(self):
        grid = create_grid(0.02, 0.001)
        info = PicardInfo()
        config = SolverConfig(dr=0.001, dt=0.25)
        _, _, substeps = _adaptive_picard_step(
            temperature_old=np.full(grid.n_nodes, 301.15),
            moisture_old=np.full(grid.n_nodes, 2.55),
            t_start=0.0,
            dt=0.25,
            environment=self.environment,
            grid=grid,
            parameters=self.parameters,
            config=config,
            info=info,
        )
        self.assertEqual(len(substeps), 1)
        self.assertEqual(info.convergence_failures, 0)
        self.assertEqual(len(info.halving_events), 0)

    def test_reference_validation_regenerates_conclusions(self):
        with tempfile.TemporaryDirectory() as directory:
            report, result = run_validation(
                self.environment,
                self.parameters,
                production_config=self.production_config,
                verbose=False,
                production_result=self.production,
                paper_difference_path=Path(directory) / "paper_table_difference.csv",
            )

        spatial_strict = report["spatial_refinement"]["strict_full_time_convergence"]
        spatial_paper = report["spatial_refinement"]["paper_window_convergence"]
        temporal_strict = report["time_refinement"]["strict_full_time_convergence"]
        temporal_paper = report["time_refinement"]["paper_window_convergence"]

        self.assertFalse(spatial_strict["moisture_passed"])
        self.assertFalse(spatial_strict["passed"])
        self.assertTrue(spatial_paper["passed"])
        self.assertTrue(temporal_strict["passed"])
        self.assertTrue(temporal_paper["passed"])
        self.assertFalse(report["strict_full_time_convergence_passed"])
        self.assertTrue(report["paper_window_convergence_passed"])
        self.assertEqual(report["final_production_grid"]["dr_m"], 6.25e-5)
        self.assertEqual(report["reference_grid"]["dr_m"], 3.125e-5)
        self.assertEqual(report["final_time_step"], 0.125)
        self.assertEqual(report["reference_time_step"], 0.0625)
        self.assertIs(result, self.production)


if __name__ == "__main__":
    unittest.main()

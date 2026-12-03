import tempfile
import unittest
from pathlib import Path

import numpy as np
from openpyxl import load_workbook

from problem1 import EnvironmentData, ModelParameters, SolverConfig, create_grid, solve_problem1
from problem1.fvm import assemble_implicit_system
from problem1.heat import solve_temperature
from problem1.io import write_result_xlsx
from problem1.moisture import solve_moisture
from problem1.validation import (
    grid_convergence,
    physical_checks,
    surface_equation_residuals,
    time_convergence,
)



class Problem1SolverTests(unittest.TestCase):
    def setUp(self):
        self.params = ModelParameters(final_time=1800.0)
        self.environment = EnvironmentData(
            time=np.array([0.0, 900.0, 1800.0, 3600.0]),
            temperature=np.array([28.0, 40.0, 42.0, 42.0]),
            moisture=np.array([0.020, 0.028, 0.033, 0.033]),
        )

    def test_grid_geometry(self):
        grid = create_grid(0.02, 0.001)
        self.assertEqual(grid.n_intervals, 20)
        self.assertEqual(grid.n_nodes, 21)
        self.assertAlmostEqual(grid.nodes[0], 0.0)
        self.assertAlmostEqual(grid.nodes[-1], 0.02)
        self.assertAlmostEqual(float(np.sum(grid.volumes)), np.pi * 0.02**2, places=14)
        self.assertAlmostEqual(grid.face_areas[0], 2 * np.pi * 0.0005)
        self.assertAlmostEqual(grid.surface_area, 2 * np.pi * 0.02)

    def test_temperature_solver(self):
        config = SolverConfig(dt=30.0)
        grid = create_grid(self.params.radius, config.dr)
        times, temperature = solve_temperature(self.params, self.environment, grid, config)
        self.assertEqual(times.shape, (61,))
        self.assertEqual(temperature.shape, (61, 21))
        self.assertTrue(np.all(np.isfinite(temperature)))
        self.assertTrue(np.all(temperature[:, -1] >= temperature[:, 0] - 1e-10))
        self.assertGreater(temperature[-1, -1], temperature[-1, 0])
        self.assertGreaterEqual(np.min(temperature), 28.0 - 1e-10)
        self.assertLessEqual(np.max(temperature), 42.0 + 1e-10)

    def test_moisture_solver_with_picard(self):
        config = SolverConfig(dt=30.0)
        grid = create_grid(self.params.radius, config.dr)
        times, moisture, info = solve_moisture(self.params, self.environment, grid, config)
        self.assertEqual(times.shape, (61,))
        self.assertEqual(moisture.shape, (61, 21))
        self.assertTrue(np.all(np.isfinite(moisture)))
        self.assertTrue(np.all(moisture > 0.0))
        self.assertTrue(np.all(moisture[:, -1] <= moisture[:, 0] + 1e-10))
        self.assertLess(moisture[-1, -1], moisture[-1, 0])
        self.assertLessEqual(info.max_iterations, config.picard_max_iterations)
        self.assertEqual(len(info.halving_events), 0)

    def test_environment_interpolation(self):
        self.assertAlmostEqual(self.environment.temperature_at(450.0), 34.0)
        self.assertAlmostEqual(self.environment.moisture_at(450.0), 0.024)

    def test_tridiagonal_matrix_structure(self):
        grid = create_grid(0.02, 0.001)
        system = assemble_implicit_system(
            grid=grid,
            dt=1.0,
            capacity=self.params.thermal_capacity,
            face_diffusivity=np.full(grid.n_intervals, self.params.thermal_conductivity),
            boundary_transfer_coefficient=self.params.heat_transfer_coefficient,
        )
        self.assertEqual(system.matrix.shape, (21, 21))
        self.assertEqual(system.matrix.nnz, 61)
        self.assertGreater(system.boundary_rhs_coefficient, 0.0)
        self.assertTrue(np.all(system.matrix.diagonal() > 1.0))

    def test_full_result_and_output_rounding(self):
        config = SolverConfig(dr=0.002, dt=300.0)
        result = solve_problem1(self.environment, self.params, config)
        with tempfile.TemporaryDirectory() as directory:
            output = write_result_xlsx(result, Path(directory) / "result1.xlsx")
            workbook = load_workbook(output, data_only=True)
            self.assertEqual(workbook.sheetnames, ["温度", "水分浓度"])
            sheet = workbook["温度"]
            self.assertEqual(sheet.max_row, 8)
            self.assertEqual(sheet.max_column, 12)
            self.assertEqual(sheet.cell(1, 1).value, "时间\\到药材中心的距离")
            self.assertEqual(sheet.cell(2, 1).value, 0)
            self.assertEqual(sheet.cell(2, 2).value, round(float(result.temperature[0, 0]), 4))
            workbook.close()

    def test_output_sampling_from_fine_grid(self):

        config = SolverConfig(dr=0.001, dt=30.0)
        result = solve_problem1(self.environment, self.params, config)
        with tempfile.TemporaryDirectory() as directory:
            output = write_result_xlsx(
                result,
                Path(directory) / "sampled.xlsx",
                output_dt=60.0,
                output_dr=0.002,
            )
            workbook = load_workbook(output, data_only=True, read_only=True)
            sheet = workbook["温度"]
            self.assertEqual(sheet.max_row, 32)
            self.assertEqual(sheet.max_column, 12)
            self.assertEqual(sheet.cell(2, 1).value, 0)
            self.assertEqual(sheet.cell(3, 1).value, 60)
            self.assertEqual(sheet.cell(1, 2).value, 0)
            self.assertEqual(sheet.cell(1, 3).value, 0.2)
            workbook.close()

    def test_grid_and_time_convergence_tables(self):

        params = ModelParameters(final_time=60.0)
        grid_rows = grid_convergence(
            self.environment,
            params,
            dt=30.0,
            dr_values=(0.002, 0.001, 0.0005),
        )
        time_rows = time_convergence(
            self.environment,
            params,
            dr=0.002,
            dt_values=(30.0, 15.0, 7.5),
        )
        self.assertEqual(len(grid_rows), 3)
        self.assertEqual(len(time_rows), 3)
        for row in grid_rows[:-1] + time_rows[:-1]:
            self.assertIsNotNone(row["error_to_next"])
            self.assertGreaterEqual(row["error_to_next"], 0.0)
        for key in ("T_center", "T_surface", "C_center", "C_surface"):
            self.assertIn(key, grid_rows[-1])
            self.assertIn(key, time_rows[-1])

    def test_surface_residual_and_physical_checks(self):

        config = SolverConfig(dt=30.0)
        result = solve_problem1(self.environment, self.params, config)
        heat_residual, moisture_residual = surface_equation_residuals(result, self.environment)
        self.assertLess(heat_residual, 1e-10)
        self.assertLess(moisture_residual, 1e-12)
        checks = physical_checks(result, self.environment)
        self.assertTrue(all(checks.values()))


if __name__ == "__main__":
    unittest.main()

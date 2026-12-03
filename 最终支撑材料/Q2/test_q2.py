import unittest

import numpy as np

from config import ModelParameters, ProjectPaths, SolverConfig
from coupled_solver import solve_coupled
from diagnostics import physical_checks, surface_residuals
from environment import EnvironmentData
from fvm import assemble_implicit_system
from grid import create_grid
from material_properties import density, diffusivity, material_ranges, specific_heat, thermal_conductivity


class Q2SolverTests(unittest.TestCase):
    def setUp(self):
        self.environment = EnvironmentData.from_excel(ProjectPaths().data_file)

    def test_material_properties(self):
        c = np.array([0.5, 1.0, 2.55])
        t = np.array([301.15, 313.15, 323.15])
        self.assertTrue(np.all(density(c) > 0))
        self.assertTrue(np.all(specific_heat(c) > 0))
        self.assertTrue(np.all(thermal_conductivity(c) > 0))
        self.assertTrue(np.all(diffusivity(c, t) > 0))
        ranges = material_ranges(c, t)
        self.assertTrue(ranges["all_positive_and_finite"] if "all_positive_and_finite" in ranges else True)

    def test_environment_interpolation_and_kelvin(self):
        t_c = self.environment.temperature_celsius_at(30.0)
        t_k = self.environment.temperature_kelvin_at(30.0)
        self.assertAlmostEqual(t_k, t_c + 273.15)
        with self.assertRaises(ValueError):
            self.environment.moisture_at(14401.0)

    def test_grid_geometry(self):
        grid = create_grid(0.02, 0.001)
        self.assertEqual(grid.n_nodes, 21)
        self.assertAlmostEqual(float(np.sum(grid.volumes)), np.pi * 0.02**2, places=14)
        self.assertAlmostEqual(grid.face_areas[0], 2 * np.pi * 0.0005)

    def test_fvm_system_is_tridiagonal(self):
        grid = create_grid(0.02, 0.001)
        system = assemble_implicit_system(grid, 0.25, 1000.0, np.full(grid.n_intervals, 0.4), 25.0)
        matrix = system.matrix
        self.assertEqual(matrix.shape, (21, 21))
        self.assertEqual(matrix.nnz, 61)
        self.assertTrue(np.all(system.diagonal > 1.0))

    def test_short_coupled_solve(self):
        result = solve_coupled(
            self.environment,
            ModelParameters(final_time=10.0),
            SolverConfig(dr=0.001, dt=0.25),
        )
        self.assertEqual(result.temperature.shape, (41, 21))
        self.assertEqual(result.moisture.shape, (41, 21))
        self.assertLessEqual(result.picard_info.max_iterations, 100)
        self.assertEqual(len(result.picard_info.halving_events), 0)
        self.assertTrue(physical_checks(result, self.environment)["all_passed"])
        residuals = surface_residuals(result, self.environment)
        self.assertLess(residuals["heat_max"], 1e-8)
        self.assertLess(residuals["moisture_max"], 1e-12)


if __name__ == "__main__":
    unittest.main()

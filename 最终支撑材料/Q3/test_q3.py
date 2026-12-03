import unittest

import numpy as np

from config import ModelParameters, ProjectPaths, SolverConfig
from environment import EnvironmentData
from fvm import bdf_coefficients
from grid import create_grid
from material_properties import validate_state
from q3_solver import PicardConvergenceError, _bdf2_step, solve


class Q3HardeningTests(unittest.TestCase):
    def setUp(self):
        self.environment = EnvironmentData.from_excel(ProjectPaths().data_file)
        self.parameters = ModelParameters(threshold_moisture=2.56, max_time=2.0)
        self.grid = create_grid(0.02, 0.02 / 100.0)

    def test_variable_step_bdf2_coefficients(self):
        a0, a1, a2 = bdf_coefficients(2.0, 2.0, False, "bdf2")
        self.assertAlmostEqual(a0, 1.5)
        self.assertAlmostEqual(a1, 2.0)
        self.assertAlmostEqual(a2, -0.5)
        a0, a1, a2 = bdf_coefficients(5.0, 2.5, False, "bdf2")
        omega = 2.0
        self.assertAlmostEqual(a0, (1 + 2 * omega) / (1 + omega))
        self.assertAlmostEqual(a1, 1 + omega)
        self.assertAlmostEqual(a2, -omega**2 / (1 + omega))

    def test_invalid_moisture_is_rejected(self):
        with self.assertRaises(ValueError):
            validate_state(np.array([-0.1]), np.array([301.15]))
        with self.assertRaises(ValueError):
            validate_state(np.array([0.0]), np.array([301.15]))
        with self.assertRaises((ValueError, FloatingPointError)):
            validate_state(np.array([np.nan]), np.array([301.15]))
        with self.assertRaises((ValueError, FloatingPointError)):
            validate_state(np.array([np.inf]), np.array([301.15]))


    def test_invalid_temperature_is_rejected(self):
        with self.assertRaises(ValueError):
            validate_state(np.array([1.0]), np.array([0.0]))
        with self.assertRaises(ValueError):
            validate_state(np.array([1.0]), np.array([-1.0]))
        with self.assertRaises((ValueError, FloatingPointError)):
            validate_state(np.array([1.0]), np.array([np.nan]))
        with self.assertRaises((ValueError, FloatingPointError)):
            validate_state(np.array([1.0]), np.array([np.inf]))


    def test_negative_moisture_step_raises_picard_error(self):
        config = SolverConfig(n_intervals=100, max_time_subdivisions=0)
        with self.assertRaises(PicardConvergenceError):
            _bdf2_step(
                temperature_old=np.full(self.grid.n_nodes, 301.15),
                moisture_old=np.full(self.grid.n_nodes, -0.1),
                temperature_previous=np.full(self.grid.n_nodes, 301.15),
                moisture_previous=np.full(self.grid.n_nodes, -0.1),
                dt=0.0625,
                dt_previous=0.0625,
                first_step=True,
                t_next=0.0625,
                environment=self.environment,
                grid=self.grid,
                parameters=self.parameters,
                config=config,
                scheme="bdf2",
            )

    def test_forced_picard_failure_is_not_accepted(self):
        config = SolverConfig(
            n_intervals=100,
            picard_max_iterations=1,
            picard_tolerance_temperature=1.0e-14,
            picard_tolerance_moisture=1.0e-14,
            max_time_subdivisions=1,
        )
        with self.assertRaises(PicardConvergenceError):
            solve(
                self.environment,
                self.parameters,
                config,
                scheme="bdf2",
                verbose=False,
            )

    def test_output_alignment_and_threshold_smoke(self):
        config = SolverConfig(
            n_intervals=100,
            early_dt=0.25,
            early_end=1.0,
            late_dt=0.25,
            event_refinement_width=0.01,
        )
        result = solve(
            self.environment,
            self.parameters,
            config,
            scheme="bdf2",
            verbose=False,
        )
        self.assertLess(result.final_max_moisture, self.parameters.threshold_moisture)
        regular_times = result.times[:-1] if result.times[-1] == result.drying_time else result.times

        for time_value in regular_times:
            self.assertAlmostEqual(time_value % 60.0, 0.0)


if __name__ == "__main__":
    unittest.main()

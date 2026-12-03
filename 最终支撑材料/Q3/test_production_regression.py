import json
import unittest

from openpyxl import load_workbook

from config import ProjectPaths


class Q3ProductionRegressionTests(unittest.TestCase):
    def test_production_report_threshold_and_configuration(self):
        paths = ProjectPaths()
        report = json.loads(paths.validation_report_file.read_text(encoding="utf-8"))
        self.assertEqual(report["production_configuration"]["N"], 1600)
        self.assertEqual(report["production_configuration"]["early_dt_s"], 0.0625)
        self.assertEqual(report["production_configuration"]["late_dt_s"], 5.0)
        self.assertEqual(report["production_configuration"]["scheme"], "bdf2")
        self.assertAlmostEqual(report["drying_time"]["hours"], 57.4734809, places=6)
        self.assertTrue(report["final_threshold_check"]["previous_bracket_satisfies_lower_bound"])
        self.assertTrue(report["final_threshold_check"]["final_below_threshold"])
        self.assertLess(report["final_threshold_check"]["final_max_moisture"], 0.15)

    def test_result3_output_alignment_and_final_state(self):
        paths = ProjectPaths()
        workbook = load_workbook(paths.result_file, read_only=False, data_only=True)
        worksheet = workbook["水分浓度"]
        rows = list(worksheet.iter_rows(min_row=2, max_col=1, values_only=True))
        times = [float(row[0]) for row in rows[:-1]]
        for time_value in times:
            self.assertAlmostEqual(time_value % 60.0, 0.0)
        final_time = float(rows[-1][0])

        self.assertNotAlmostEqual(final_time % 60.0, 0.0)
        self.assertAlmostEqual(final_time, 206904.53125, places=6)
        workbook.close()


if __name__ == "__main__":
    unittest.main()

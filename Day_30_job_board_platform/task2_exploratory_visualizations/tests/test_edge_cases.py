import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from src.config_loader import load_settings, resolve_safe_path
from src.data_generator import generate_job_board_dataset
from src.exceptions import DataValidationError, SecurityViolationError
from src.validators import validate_visualization_input
from src.visualizer import generate_all_charts


class TestVisualizationsEdgeCases(unittest.TestCase):
    def setUp(self):
        self.root = Path(__file__).resolve().parent.parent
        self.cfg = load_settings(Path("config/settings.json"), self.root)

    def test_empty_dataframe_rejected(self):
        with self.assertRaises(DataValidationError):
            validate_visualization_input(pd.DataFrame(), self.cfg)

    def test_missing_column_rejected(self):
        df = generate_job_board_dataset(num_records=40, seed=2).drop(columns=["remote_policy"])
        with self.assertRaises(DataValidationError):
            validate_visualization_input(df, self.cfg)

    def test_single_category_and_null_salaries_still_render(self):
        df = generate_job_board_dataset(num_records=60, seed=3)
        df["experience_level"] = "Senior"
        df.loc[:10, "salary_min_usd"] = np.nan
        with tempfile.TemporaryDirectory() as tmp:
            charts = generate_all_charts(df, Path(tmp), self.cfg)
            self.assertEqual(len(charts), 4)

    def test_path_traversal_blocked(self):
        with self.assertRaises(SecurityViolationError):
            resolve_safe_path(self.root, "../outside_chart.png")


if __name__ == "__main__":
    unittest.main()

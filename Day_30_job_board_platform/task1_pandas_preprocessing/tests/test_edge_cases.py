import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from src.config_loader import load_settings, resolve_safe_path
from src.data_generator import generate_job_board_dataset
from src.exceptions import ConfigValidationError, DataValidationError, SecurityViolationError
from src.preprocessor import clean_and_engineer_features, split_and_encode
from src.validators import validate_input_dataframe


class TestPreprocessingEdgeCases(unittest.TestCase):
    def setUp(self):
        self.root = Path(__file__).resolve().parent.parent
        self.cfg = load_settings(Path("config/settings.json"), self.root)

    def test_empty_dataframe_rejected(self):
        with self.assertRaises(DataValidationError):
            validate_input_dataframe(pd.DataFrame(), self.cfg)

    def test_missing_required_column_rejected(self):
        df = generate_job_board_dataset(num_records=50, seed=1).drop(columns=["salary_min_usd"])
        with self.assertRaisesRegex(DataValidationError, "Missing required columns"):
            validate_input_dataframe(df, self.cfg)

    def test_excessive_nulls_rejected(self):
        df = generate_job_board_dataset(num_records=50, seed=1)
        df.loc[:30, "salary_min_usd"] = np.nan
        with self.assertRaisesRegex(DataValidationError, "max missing ratio"):
            validate_input_dataframe(df, self.cfg)

    def test_out_of_bounds_salary_rejected(self):
        df = generate_job_board_dataset(num_records=50, seed=1)
        df.loc[0, "salary_min_usd"] = -5000.0
        with self.assertRaisesRegex(DataValidationError, "domain bounds"):
            validate_input_dataframe(df, self.cfg)

    def test_unseen_category_in_test_split_handled_gracefully(self):
        df = generate_job_board_dataset(num_records=200, seed=7)
        df.loc[df.index[-1], "role_category"] = "Quantum AI Architect"
        cleaned, _ = clean_and_engineer_features(df, self.cfg)
        splits, _ = split_and_encode(cleaned, self.cfg)
        self.assertFalse(np.isnan(splits.X_test).any())

    def test_path_traversal_blocked(self):
        with self.assertRaises(SecurityViolationError):
            resolve_safe_path(self.root, "../../etc/passwd")

    def test_invalid_split_ratios_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            (tmp_path / "bad.json").write_text(
                json.dumps({"split": {"train_ratio": 0.8, "val_ratio": 0.2, "test_ratio": 0.2}})
            )
            with self.assertRaises(ConfigValidationError):
                load_settings(Path("bad.json"), tmp_path)


if __name__ == "__main__":
    unittest.main()

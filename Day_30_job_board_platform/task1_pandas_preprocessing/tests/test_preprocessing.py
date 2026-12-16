import unittest
from pathlib import Path
import numpy as np
from src.config_loader import load_settings
from src.data_generator import generate_job_board_dataset
from src.preprocessor import clean_and_engineer_features, split_and_encode
from src.validators import validate_input_dataframe


class TestPreprocessingPipeline(unittest.TestCase):
    def test_end_to_end_pipeline_1000_rows(self):
        root = Path(__file__).resolve().parent.parent
        cfg = load_settings(Path("config/settings.json"), root)
        df = generate_job_board_dataset(num_records=1000, seed=42)
        val = validate_input_dataframe(df, cfg)
        self.assertGreaterEqual(val["row_count"], 1000)

        cleaned, stats = clean_and_engineer_features(df, cfg)
        self.assertGreaterEqual(stats["duplicates_removed"], 1)
        self.assertIn("salary_midpoint_usd", cleaned.columns)
        self.assertLess(cleaned["salary_max_usd"].max(), 850000.0)

        splits, _ = split_and_encode(cleaned, cfg)
        self.assertEqual(
            splits.X_train.shape[0] + splits.X_val.shape[0] + splits.X_test.shape[0],
            len(cleaned),
        )
        self.assertFalse(np.isnan(splits.X_train).any())
        self.assertFalse(np.isnan(splits.X_test).any())


if __name__ == "__main__":
    unittest.main()

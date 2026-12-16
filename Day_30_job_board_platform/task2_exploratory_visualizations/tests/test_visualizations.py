import tempfile
import unittest
from pathlib import Path
from src.config_loader import load_settings
from src.data_generator import generate_job_board_dataset
from src.validators import validate_visualization_input
from src.visualizer import generate_all_charts


class TestVisualizationsPipeline(unittest.TestCase):
    def test_charts_generated_and_non_empty(self):
        root = Path(__file__).resolve().parent.parent
        cfg = load_settings(Path("config/settings.json"), root)
        df = generate_job_board_dataset(num_records=800, seed=42)
        val = validate_visualization_input(df, cfg)
        self.assertGreaterEqual(val["row_count"], 800)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            charts = generate_all_charts(df, tmp_path, cfg)
            self.assertEqual(len(charts), 4)
            for fname in charts:
                fpath = tmp_path / fname
                self.assertTrue(fpath.exists())
                self.assertGreater(fpath.stat().st_size, 10_000)


if __name__ == "__main__":
    unittest.main()

import tempfile
import unittest
from pathlib import Path
import pandas as pd
from models.regression import train_and_evaluate


class RegressionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.csv = Path(self.temp.name) / "deliveries.csv"
        n = 60
        pd.DataFrame({
            "distance_km": [float(i % 10 + 1) for i in range(n)],
            "preparation_time_min": [float(i % 20 + 5) for i in range(n)],
            "partner_experience_years": [float(i % 5) for i in range(n)],
            "traffic_level": [["low", "medium", "high"][i % 3] for i in range(n)],
            "weather": [["clear", "rainy"][i % 2] for i in range(n)],
            "delivery_time_min": [20.0 + i % 30 for i in range(n)],
        }).to_csv(self.csv, index=False)

    def tearDown(self):
        self.temp.cleanup()

    def test_training_returns_metrics(self):
        result = train_and_evaluate(self.csv)
        self.assertEqual(result["records"], 60)
        self.assertGreaterEqual(result["mse"], 0)
        self.assertGreaterEqual(result["training_seconds"], 0)

    def test_missing_column_fails(self):
        pd.DataFrame({"distance_km": [1]}).to_csv(self.csv, index=False)
        with self.assertRaises(ValueError):
            train_and_evaluate(self.csv)

    def test_empty_file_fails(self):
        pd.DataFrame(columns=[
            "distance_km", "preparation_time_min", "partner_experience_years",
            "traffic_level", "weather", "delivery_time_min"
        ]).to_csv(self.csv, index=False)
        with self.assertRaises(ValueError):
            train_and_evaluate(self.csv)


if __name__ == "__main__":
    unittest.main()

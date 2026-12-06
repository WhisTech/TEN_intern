import tempfile
import unittest
from pathlib import Path

import pandas as pd
from models.sentiment import train_and_evaluate


class SentimentTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.csv = Path(self.temp.name) / "reviews.csv"
        rows = []
        samples = {
            "positive": ["great fast delivery", "fresh tasty food", "excellent service"],
            "negative": ["late cold food", "terrible slow service", "wrong order"],
            "neutral": ["order was delivered", "food was in a bag", "delivery is complete"],
        }
        for label, texts in samples.items():
            for i in range(12):
                rows.append({"review_text": texts[i % len(texts)], "sentiment": label})
        pd.DataFrame(rows).to_csv(self.csv, index=False)

    def tearDown(self):
        self.temp.cleanup()

    def test_training_returns_metrics(self):
        result = train_and_evaluate(self.csv)
        self.assertEqual(result["records"], 36)
        self.assertIn("accuracy", result)
        self.assertIn("macro_f1", result)

    def test_blank_review_fails(self):
        pd.DataFrame({
            "review_text": ["", "good", "bad"],
            "sentiment": ["neutral", "positive", "negative"],
        }).to_csv(self.csv, index=False)
        with self.assertRaises(ValueError):
            train_and_evaluate(self.csv)

    def test_missing_column_fails(self):
        pd.DataFrame({"review_text": ["good"]}).to_csv(self.csv, index=False)
        with self.assertRaises(ValueError):
            train_and_evaluate(self.csv)


if __name__ == "__main__":
    unittest.main()

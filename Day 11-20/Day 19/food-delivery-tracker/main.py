import json

import numpy as np
import pandas as pd
from config.settings import (
    DATA_DIR,
    DELIVERIES_CSV,
    N_RECORDS,
    RANDOM_STATE,
    REPORTS_DIR,
    REVIEWS_CSV,
    TEST_SIZE,
)
from models.regression import train_and_evaluate as run_regression
from models.sentiment import train_and_evaluate as run_sentiment


def create_sample_datasets():
    """Create reproducible demo data only when the CSV files are absent."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(RANDOM_STATE)

    if not DELIVERIES_CSV.exists():
        n = N_RECORDS
        distance = rng.uniform(0.5, 20, n)
        prep = rng.integers(5, 36, n)
        experience = rng.uniform(0, 10, n)
        traffic = rng.choice(["low", "medium", "high"], n, p=[0.30, 0.45, 0.25])
        weather = rng.choice(["clear", "rainy", "stormy"], n, p=[0.65, 0.28, 0.07])
        traffic_delay = pd.Series(traffic).map({"low": 2, "medium": 8, "high": 18}).to_numpy()
        weather_delay = pd.Series(weather).map({"clear": 0, "rainy": 6, "stormy": 13}).to_numpy()
        noise = rng.normal(0, 3, n)
        delivery_time = np.maximum(
            8, 5 + distance * 2.2 + prep * 0.75 + traffic_delay
            + weather_delay - experience * 0.35 + noise
        )
        pd.DataFrame({
            "distance_km": distance.round(2),
            "preparation_time_min": prep,
            "partner_experience_years": experience.round(2),
            "traffic_level": traffic,
            "weather": weather,
            "delivery_time_min": delivery_time.round(2),
        }).to_csv(DELIVERIES_CSV, index=False)

    if not REVIEWS_CSV.exists():
        # Synthetic example reviews for demonstrating the pipeline.
        examples = {
            "positive": [
                "food arrived hot and fresh", "excellent delivery service",
                "quick delivery and friendly driver", "great experience loved the meal",
                "order was perfect and arrived early", "fresh food and fast service",
                "very happy with the delivery", "delicious meal arrived on time",
            ],
            "negative": [
                "food arrived cold and late", "terrible delivery experience",
                "driver was rude and order was delayed", "meal was spilled and cold",
                "very poor service not happy", "wrong order and slow delivery",
                "food was stale and delivery took forever", "bad experience with the driver",
            ],
            "neutral": [
                "delivery took around thirty minutes", "the order was delivered",
                "food and packaging were as expected", "driver left the order at the door",
                "received the meal in the evening", "the order contained two items",
                "delivery status changed to completed", "the meal was in a paper bag",
            ],
        }
        labels = np.array(list(examples.keys()))
        texts = np.empty(N_RECORDS, dtype=object)
        sentiments = np.empty(N_RECORDS, dtype=object)
        for i in range(N_RECORDS):
            label = labels[i % len(labels)]
            base = examples[label][rng.integers(0, len(examples[label]))]
            texts[i] = base
            sentiments[i] = label
        order = rng.permutation(N_RECORDS)
        pd.DataFrame({
            "review_text": texts[order],
            "sentiment": sentiments[order],
        }).to_csv(REVIEWS_CSV, index=False)


def main():
    create_sample_datasets()
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    print("\\n=== FOOD DELIVERY TRACKER: DAY 19 ===")
    print(f"Dataset target: {N_RECORDS:,} records each")
    regression = run_regression(DELIVERIES_CSV, RANDOM_STATE, TEST_SIZE)
    sentiment = run_sentiment(REVIEWS_CSV, RANDOM_STATE, TEST_SIZE)

    results = {"regression": regression, "sentiment": sentiment}
    report_path = REPORTS_DIR / "performance.json"
    report_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("\\n--- Regression: Delivery Time Prediction ---")
    for key, value in regression.items():
        print(f"{key}: {value}")
    print("\\n--- Classification: Customer Sentiment ---")
    for key, value in sentiment.items():
        if key != "classification_report":
            print(f"{key}: {value}")
    print(f"\\nFull report saved to: {report_path}")
    print("Completed successfully.")


if __name__ == "__main__":
    main()

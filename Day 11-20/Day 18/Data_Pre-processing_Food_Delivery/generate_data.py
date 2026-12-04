
import json
import numpy as np
import pandas as pd
from pathlib import Path
BASE_DIR = Path(__file__).resolve().parent

def generate_dataset(config):

    np.random.seed(config["random_state"])
    n = config["dataset_size"]

    # Generate delivery records
    df = pd.DataFrame({
        "order_id": range(1, n + 1),
        "distance_km": np.random.uniform(1, 20, n).round(2),
        "restaurant_rating": np.random.uniform(2.5, 5, n).round(1),
        "traffic_level": np.random.choice(
            ["Low", "Medium", "High"], n
        ),
        "weather": np.random.choice(
            ["Clear", "Rainy", "Cloudy"], n
        ),
        "vehicle_type": np.random.choice(
            ["Bike", "Scooter", "Car"], n
        ),
        "time_of_day": np.random.choice(
            ["Morning", "Afternoon", "Night"], n
        ),
        "festival": np.random.choice(
            ["Yes", "No"], n
        )
    })

    # Generate delivery time target
    df["delivery_time_minutes"] = (
        10
        + df["distance_km"] * 3
        + df["traffic_level"].map({
            "Low": 2, "Medium": 8, "High": 18
        })
        + df["weather"].map({
            "Clear": 0, "Cloudy": 3, "Rainy": 10
        })
        + np.random.normal(0, 5, n)
    ).round(1)

    # Add missing values
    for col in ["distance_km", "restaurant_rating", "weather"]:
        missing_rows = df.sample(
            frac=0.02,
            random_state=config["random_state"]
        ).index
        df.loc[missing_rows, col] = np.nan

    # Add outliers
    outlier_rows = df.sample(
        frac=0.01,
        random_state=config["random_state"] + 1
    ).index

    df.loc[outlier_rows, "distance_km"] = 150

    # Add duplicate records
    duplicates = df.sample(
        n=100,
        random_state=config["random_state"] + 2
    )

    df = pd.concat([df, duplicates], ignore_index=True)

    # Save dataset
    output_path = BASE_DIR / config["input_file"]
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(output_path, index=False)

    print("\nDataset generated successfully!")
    print(f"Original records: {n:,}")
    print(f"Total records: {len(df):,}")
    print(f"Duplicate records added: 100")
    print(f"Dataset saved: {output_path}")

    print("\nDataset preview:")
    print(df.head())

    print("\nMissing values:")
    print(df.isnull().sum())


if __name__ == "__main__":

    BASE_DIR = Path(__file__).resolve().parent

    with open(BASE_DIR / "config.json", "r") as file:
        config = json.load(file)

    generate_dataset(config)


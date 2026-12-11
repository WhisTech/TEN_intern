"""Small, configurable personal-finance data pipeline."""
import argparse
import time
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

def load_settings(path=ROOT / "settings.toml"):
    with open(path, "rb") as f:
        return tomllib.load(f)["tracker"]

def validate_transactions(df):
    required = {"date", "category", "amount", "type"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if df.empty:
        raise ValueError("Transactions cannot be empty")
    if df[list(required)].isnull().any().any():
        raise ValueError("Required fields cannot be null")
    if not pd.to_numeric(df["amount"], errors="coerce").notna().all():
        raise ValueError("Amount must be numeric")
    if (df["amount"] < 0).any():
        raise ValueError("Amount cannot be negative")
    if not set(df["type"].unique()).issubset({"income", "expense"}):
        raise ValueError("Type must be income or expense")
    return df

def make_transactions(n=65000, seed=42):
    if not isinstance(n, int) or n <= 0:
        raise ValueError("Record count must be a positive integer")
    rng = np.random.default_rng(seed)
    categories = np.array(["food", "travel", "rent", "salary", "shopping", "utilities"])
    types = rng.choice(["income", "expense"], n, p=[0.2, 0.8])
    amounts = np.round(rng.uniform(50, 5000, n), 2)
    amounts[types == "income"] *= 3
    return pd.DataFrame({
        "date": pd.date_range("2025-01-01", periods=n, freq="min"),
        "category": rng.choice(categories, n),
        "amount": amounts,
        "type": types,
    })

def summarize(df):
    validate_transactions(df)
    income = float(df.loc[df.type == "income", "amount"].sum())
    expenses = float(df.loc[df.type == "expense", "amount"].sum())
    by_category = df.groupby("category", observed=True)["amount"].sum().sort_values(ascending=False)
    return {"records": len(df), "income": income, "expenses": expenses,
            "balance": income - expenses, "by_category": by_category.to_dict()}

def numpy_analysis(df):
    """Vectorized features, dot product, 2-D transform and 3-D reshape."""
    validate_transactions(df)
    amounts = df["amount"].to_numpy(dtype=np.float64)
    signed = np.where(df["type"].to_numpy() == "income", amounts, -amounts)
    features = np.column_stack((amounts, signed, amounts ** 2))
    weights = np.array([0.5, 1.0, 0.0001])
    weighted_score = features @ weights                 # matrix-vector dot product
    matrix = features[:(len(features)//3)*3].reshape(-1, 3, 3) if len(features) >= 3 else features.reshape(1, len(features), 3)
    transform = np.array([[1.0, 0.1, 0.0], [0.0, 1.0, 0.2], [0.1, 0.0, 1.0]])
    transformed = matrix @ transform                    # batched 3-D matrix multiplication
    return {"feature_shape": features.shape,
            "dot_product_total": float(np.dot(weighted_score, np.ones(len(weighted_score)))),
            "transformed_shape": transformed.shape,
            "transformed_sample": transformed[0].round(2).tolist()}

def run(n=65000, seed=42):
    start = time.perf_counter()
    df = make_transactions(n, seed)
    generated = time.perf_counter()
    summary = summarize(df)
    summarized = time.perf_counter()
    numeric = numpy_analysis(df)
    finished = time.perf_counter()
    timings = {"generation_seconds": round(generated-start, 4),
               "pandas_summary_seconds": round(summarized-generated, 4),
               "numpy_analysis_seconds": round(finished-summarized, 4),
               "total_seconds": round(finished-start, 4)}
    return summary, numeric, timings

def main():
    parser = argparse.ArgumentParser(description="Run the Personal Finance Tracker pipeline")
    parser.add_argument("--records", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()
    cfg = load_settings()
    summary, numeric, timings = run(args.records or cfg["records"], args.seed if args.seed is not None else cfg["seed"])
    print("PERSONAL FINANCE TRACKER")
    print(f"Records: {summary['records']:,} | Currency: {cfg['currency']}")
    print(f"Income: ₹{summary['income']:,.2f} | Expenses: ₹{summary['expenses']:,.2f} | Balance: ₹{summary['balance']:,.2f}")
    print("Category totals:", summary["by_category"])
    print("NumPy:", numeric)
    print("Timings (seconds):", timings)

if __name__ == "__main__":
    main()

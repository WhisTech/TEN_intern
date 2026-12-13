from pathlib import Path

import numpy as np
import pandas as pd


def generate_transactions(n_rows: int = 70_000, random_state: int = 42) -> pd.DataFrame:
    """Generate deterministic, entirely synthetic finance transactions."""
    if n_rows < 10:
        raise ValueError("n_rows must be at least 10")
    rng = np.random.default_rng(random_state)
    categories = np.array(["Food", "Transport", "Shopping", "Bills", "Health", "Salary", "Entertainment"])
    payment = np.array(["UPI", "Card", "Cash", "Net Banking"])
    txn_type = rng.choice(["expense", "income"], n_rows, p=[0.86, 0.14])
    category = rng.choice(categories, n_rows, p=[.23,.14,.16,.14,.08,.14,.11])
    # Align salary category with income often, while retaining realistic category variety.
    category = np.where(txn_type == "income", "Salary", category)
    amount = np.where(txn_type == "income",
                      rng.lognormal(8.2, .55, n_rows),
                      rng.lognormal(5.0, .8, n_rows))
    # Add a small number of extreme but valid values to exercise outlier handling.
    outlier_idx = rng.choice(n_rows, max(1, n_rows // 1000), replace=False)
    amount[outlier_idx] *= 18
    dates = pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.integers(0, 730, n_rows), unit="D")
    balance = np.maximum(0, rng.normal(45_000, 18_000, n_rows) + np.cumsum(
        np.where(txn_type == "income", amount, -amount)) / 12)
    df = pd.DataFrame({
        "transaction_date": dates.astype(str),
        "amount": amount.round(2),
        "category": category,
        "payment_method": rng.choice(payment, n_rows),
        "transaction_type": txn_type,
        "merchant_type": rng.choice(["Online", "Retail", "Utility", "Employer", "Other"], n_rows),
        "account_type": rng.choice(["Savings", "Current", "Credit"], n_rows, p=[.72,.18,.10]),
        "is_weekend": (dates.dayofweek >= 5).astype(int),
        "month": dates.month,
        "day_of_week": dates.dayofweek,
        "balance_after": balance.round(2)
    })
    # Inject realistic missingness and one duplicate for preprocessing validation.
    for col in ["category", "payment_method", "merchant_type"]:
        mask = rng.random(n_rows) < .003
        df.loc[mask, col] = np.nan
    mask = rng.random(n_rows) < .002
    df.loc[mask, "balance_after"] = np.nan
    if n_rows >= 100:
        df.loc[n_rows - 1] = df.loc[n_rows - 2]
    return df

def save_sample(path: str | Path, n_rows: int = 70_000, random_state: int = 42) -> pd.DataFrame:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_transactions(n_rows, random_state)
    df.to_csv(path, index=False)
    return df

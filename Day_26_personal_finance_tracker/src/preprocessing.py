import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder

REQUIRED_COLUMNS = [
    "transaction_date", "amount", "category", "payment_method",
    "transaction_type", "merchant_type", "account_type", "is_weekend",
    "month", "day_of_week", "balance_after"
]
CATEGORICAL = ["category", "payment_method", "transaction_type", "merchant_type", "account_type"]
NUMERIC = ["amount", "is_weekend", "month", "day_of_week", "balance_after"]

def validate_schema(df: pd.DataFrame) -> None:
    if df.empty:
        raise ValueError("Input CSV contains no rows")
    missing = sorted(set(REQUIRED_COLUMNS) - set(df.columns))
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    validate_schema(df)
    data = df[REQUIRED_COLUMNS].copy()
    data["transaction_date"] = pd.to_datetime(data["transaction_date"], errors="coerce")
    for col in NUMERIC:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    data = data.dropna(subset=["transaction_date", "amount"])
    data = data[data["amount"] >= 0]
    data = data.drop_duplicates().reset_index(drop=True)
    if data.empty:
        raise ValueError("No valid records remain after essential input validation")
    for col in CATEGORICAL:
        data[col] = data[col].fillna("Unknown").astype(str).str.strip()
        data.loc[data[col] == "", col] = "Unknown"
    for col in NUMERIC:
        if data[col].isna().any():
            median = data[col].median()
            data[col] = data[col].fillna(0 if pd.isna(median) else median)
    data["month"] = data["month"].clip(1, 12)
    data["day_of_week"] = data["day_of_week"].clip(0, 6)
    data["is_weekend"] = data["is_weekend"].clip(0, 1).round().astype(int)
    return data

def split_and_encode(data: pd.DataFrame, test_size: float = .2, random_state: int = 42,
                     lower_q: float = .01, upper_q: float = .99):
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1")
    if not 0 <= lower_q < upper_q <= 1:
        raise ValueError("Outlier quantiles must satisfy 0 <= lower < upper <= 1")
    stratify = data["transaction_type"] if data["transaction_type"].value_counts().min() >= 2 else None
    train, test = train_test_split(data, test_size=test_size, random_state=random_state, stratify=stratify)
    train, test = train.copy(), test.copy()

    # Learn clipping bounds from training data only.
    bounds = {}
    for col in ["amount", "balance_after"]:
        lo, hi = train[col].quantile([lower_q, upper_q]).tolist()
        bounds[col] = (float(lo), float(hi))
        train[col] = train[col].clip(lo, hi)
        test[col] = test[col].clip(lo, hi)

    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    encoder.fit(train[CATEGORICAL])
    feature_names = list(NUMERIC) + list(encoder.get_feature_names_out(CATEGORICAL))
    X_train = pd.DataFrame(
        __import__("numpy").hstack([train[NUMERIC].to_numpy(), encoder.transform(train[CATEGORICAL])]),
        columns=feature_names, index=train.index
    )
    X_test = pd.DataFrame(
        __import__("numpy").hstack([test[NUMERIC].to_numpy(), encoder.transform(test[CATEGORICAL])]),
        columns=feature_names, index=test.index
    )
    y_train, y_test = train["transaction_type"].copy(), test["transaction_type"].copy()
    return train, test, X_train, X_test, y_train, y_test, bounds

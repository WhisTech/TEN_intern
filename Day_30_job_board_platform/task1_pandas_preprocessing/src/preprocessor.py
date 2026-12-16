from dataclasses import dataclass
from typing import Any, Dict, Tuple
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from .exceptions import DataValidationError


@dataclass
class PreprocessedSplits:
    X_train: np.ndarray
    X_val: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    feature_names: list
    stats: Dict[str, Any]


def clean_and_engineer_features(df: pd.DataFrame, cfg: Dict[str, Any]) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Deduplicate, enforce salary consistency, engineer domain features, and clip outliers."""
    id_col = cfg["data"]["id_column"]
    before_rows = len(df)
    cleaned = df.drop_duplicates(subset=[id_col], keep="first").copy()
    dedup_removed = before_rows - len(cleaned)

    # Coerce numeric columns cleanly
    num_raw = ["salary_min_usd", "salary_max_usd", "years_experience_req", "skills_count", "applicant_count", "days_open"]
    for col in num_raw:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    # Impute salary_min before computing spread/midpoint if missing
    med_min = cleaned["salary_min_usd"].median()
    cleaned["salary_min_usd"] = cleaned["salary_min_usd"].fillna(med_min)
    cleaned["salary_max_usd"] = cleaned["salary_max_usd"].fillna(cleaned["salary_min_usd"] + 15000.0)

    # Ensure salary_max >= salary_min
    inverted_mask = cleaned["salary_max_usd"] < cleaned["salary_min_usd"]
    inverted_fixed = int(inverted_mask.sum())
    if inverted_fixed > 0:
        cleaned.loc[inverted_mask, "salary_max_usd"] = cleaned.loc[inverted_mask, "salary_min_usd"]

    # IQR outlier clipping on configured columns
    outlier_cfg = cfg["outliers"]
    mult = float(outlier_cfg["iqr_multiplier"])
    outlier_counts: Dict[str, int] = {}
    for col in outlier_cfg["columns"]:
        q1 = cleaned[col].quantile(0.25)
        q3 = cleaned[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - mult * iqr
        upper = q3 + mult * iqr
        clipped_mask = (cleaned[col] < lower) | (cleaned[col] > upper)
        outlier_counts[col] = int(clipped_mask.sum())
        cleaned[col] = cleaned[col].clip(lower=lower, upper=upper)

    # Domain feature engineering
    cleaned["salary_spread_usd"] = (cleaned["salary_max_usd"] - cleaned["salary_min_usd"]).round(2)
    cleaned["salary_midpoint_usd"] = ((cleaned["salary_max_usd"] + cleaned["salary_min_usd"]) / 2.0).round(2)
    cleaned["applicants_per_day"] = (
        cleaned["applicant_count"] / cleaned["days_open"].clip(lower=1.0)
    ).round(4)

    stats = {
        "rows_before_dedup": before_rows,
        "rows_after_dedup": len(cleaned),
        "duplicates_removed": dedup_removed,
        "inverted_salaries_fixed": inverted_fixed,
        "outliers_clipped_by_col": outlier_counts,
    }
    return cleaned, stats


def split_and_encode(
    cleaned_df: pd.DataFrame, cfg: Dict[str, Any]
) -> Tuple[PreprocessedSplits, ColumnTransformer]:
    """Split into train/val/test BEFORE fitting encoders/scalers to prevent data leakage."""
    target_col = cfg["data"]["target_column"]
    seed = int(cfg["project"]["random_seed"])
    split_cfg = cfg["split"]

    feat_cfg = cfg["features"]
    num_cols = feat_cfg["numeric_columns"]
    ord_dict = feat_cfg["ordinal_columns"]
    ord_cols = list(ord_dict.keys())
    ord_categories = [ord_dict[c] for c in ord_cols]
    nom_cols = feat_cfg["nominal_columns"]

    all_feature_cols = num_cols + ord_cols + nom_cols
    X = cleaned_df[all_feature_cols].copy()
    y = cleaned_df[target_col].to_numpy(dtype=np.int64)

    strat = y if split_cfg.get("stratify", True) else None
    test_size = float(split_cfg["test_ratio"])
    val_rel_size = float(split_cfg["val_ratio"]) / (1.0 - test_size)

    try:
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=test_size, random_state=seed, stratify=strat
        )
        strat_temp = y_temp if split_cfg.get("stratify", True) else None
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=val_rel_size, random_state=seed, stratify=strat_temp
        )
    except ValueError as exc:
        raise DataValidationError(f"Stratified split failed (check class counts): {exc}") from exc

    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    ord_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OrdinalEncoder(
                    categories=ord_categories,
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
            ),
        ]
    )
    nom_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    transformer = ColumnTransformer(
        transformers=[
            ("num", num_pipe, num_cols),
            ("ord", ord_pipe, ord_cols),
            ("nom", nom_pipe, nom_cols),
        ],
        remainder="drop",
    )

    X_train_enc = transformer.fit_transform(X_train)
    X_val_enc = transformer.transform(X_val)
    X_test_enc = transformer.transform(X_test)
    feature_names = list(transformer.get_feature_names_out())

    splits = PreprocessedSplits(
        X_train=X_train_enc,
        X_val=X_val_enc,
        X_test=X_test_enc,
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
        feature_names=feature_names,
        stats={
            "train_shape": list(X_train_enc.shape),
            "val_shape": list(X_val_enc.shape),
            "test_shape": list(X_test_enc.shape),
            "train_positive_rate": round(float(y_train.mean()), 4),
            "val_positive_rate": round(float(y_val.mean()), 4),
            "test_positive_rate": round(float(y_test.mean()), 4),
        },
    )
    return splits, transformer

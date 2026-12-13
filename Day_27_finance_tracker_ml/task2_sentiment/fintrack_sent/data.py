"""Data generation, loading and validation for transaction-note sentiment.

Finance Tracker use case: users add a free-text note to each transaction
("refund pending at zomato"). Classifying it as negative/neutral/positive helps
surface problem merchants and unhappy spending.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .errors import DataValidationError

LABELS = ["negative", "neutral", "positive"]
REQUIRED_COLUMNS = ["text", "label"]

_NEG = ["overcharged", "terrible service", "waste of money", "very disappointed", "hidden fees",
        "refund pending", "looks like a scam", "rude staff", "late delivery", "poor quality"]
_NEU = ["monthly payment", "paid on time", "regular purchase", "bill for the month",
        "transfer to savings", "routine expense", "weekly groceries", "subscription renewal",
        "recharge done", "standard fee"]
_POS = ["great deal", "love it", "excellent service", "very happy", "saved a lot",
        "worth every rupee", "fantastic value", "smooth experience", "great cashback",
        "friendly staff"]
_PHRASES = [_NEG, _NEU, _POS]  # same order as LABELS
_CONTEXT = ["at swiggy", "for rent", "electricity", "metro card", "amazon order", "gym",
            "movie night", "petrol", "doctor visit", "college fees", "zomato", "uber ride"]
_FILLER = ["today", "again", "this week", "online", "by upi", "by card", "cash", "last night"]


def generate_notes(n: int, seed: int = 42, label_noise: float = 0.03) -> pd.DataFrame:
    """Synthetic notes. 15% mix in a phrase from another class and `label_noise`
    of labels are flipped, so the task is not trivially 100% accurate."""
    if n <= 0:
        raise DataValidationError("Cannot generate a non-positive number of records")
    rng = np.random.default_rng(seed)
    cls = rng.integers(0, 3, n)
    p1 = rng.integers(0, 10, n)
    p2 = rng.integers(0, 10, n)
    other = (cls + rng.integers(1, 3, n)) % 3
    mix = rng.random(n) < 0.15
    ctx = rng.integers(0, len(_CONTEXT), n)
    fill = rng.integers(0, len(_FILLER), n)
    flip = rng.random(n) < label_noise
    flipped = (cls + rng.integers(1, 3, n)) % 3
    final = np.where(flip, flipped, cls)

    texts = []
    for i in range(n):
        parts = [_PHRASES[cls[i]][p1[i]]]
        if mix[i]:
            parts.append(_PHRASES[other[i]][p2[i]])
        parts.append(_CONTEXT[ctx[i]])
        parts.append(_FILLER[fill[i]])
        texts.append(" ".join(parts))
    return pd.DataFrame({"text": texts, "label": [LABELS[k] for k in final]})


def validate_dataframe(df, min_records, max_records, max_text_chars, min_per_class) -> pd.DataFrame:
    """Return a clean DataFrame (text, label) or raise DataValidationError."""
    if not isinstance(df, pd.DataFrame):
        raise DataValidationError("Input must be a pandas DataFrame")
    if df.empty:
        raise DataValidationError("Dataset is empty")
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise DataValidationError(f"Missing required column(s): {missing}")
    if len(df) < min_records:
        raise DataValidationError(f"Need at least {min_records} rows, got {len(df)}")
    if len(df) > max_records:
        raise DataValidationError(f"Too many rows ({len(df)}); limit is {max_records}")

    text = df["text"]
    if text.isna().any():
        raise DataValidationError(f"'text' has {int(text.isna().sum())} missing value(s)")
    if not text.map(lambda v: isinstance(v, str)).all():
        raise DataValidationError("'text' must contain only strings")
    text = text.str.strip()
    if (text.str.len() == 0).any():
        raise DataValidationError("'text' contains empty or whitespace-only value(s)")
    if (text.str.len() > max_text_chars).any():
        raise DataValidationError(f"'text' has value(s) longer than {max_text_chars} characters")

    label = df["label"]
    if label.isna().any():
        raise DataValidationError(f"'label' has {int(label.isna().sum())} missing value(s)")
    label = label.astype(str).str.strip().str.lower()
    unknown = sorted(set(label) - set(LABELS))
    if unknown:
        raise DataValidationError(f"Unknown label(s) {unknown[:5]}; allowed: {LABELS}")
    counts = label.value_counts()
    for name in LABELS:
        if int(counts.get(name, 0)) < min_per_class:
            raise DataValidationError(
                f"Class '{name}' needs at least {min_per_class} examples "
                f"(has {int(counts.get(name, 0))})"
            )
    return pd.DataFrame({"text": text.to_numpy(), "label": label.to_numpy()})


def load_csv(path, max_input_mb) -> pd.DataFrame:
    """Safely read a CSV with columns text,label (all read as strings)."""
    p = Path(path)
    if not p.is_file():
        raise DataValidationError(f"Input file not found: {p}")
    if p.suffix.lower() != ".csv":
        raise DataValidationError("Input file must have a .csv extension")
    size_mb = p.stat().st_size / (1024 * 1024)
    if size_mb > max_input_mb:
        raise DataValidationError(f"Input file is {size_mb:.1f} MB; limit is {max_input_mb} MB")
    try:
        # keep_default_na=False: blank cells stay "" and are caught by validation.
        return pd.read_csv(p, dtype=str, keep_default_na=False)
    except pd.errors.EmptyDataError as exc:
        raise DataValidationError("CSV file is empty") from exc
    except (pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise DataValidationError(f"CSV could not be parsed: {exc}") from exc

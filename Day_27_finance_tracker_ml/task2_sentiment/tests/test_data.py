import numpy as np
import pandas as pd
import pytest

from fintrack_sent.data import LABELS, generate_notes, load_csv, validate_dataframe
from fintrack_sent.errors import DataValidationError


def good(n=300):
    return generate_notes(n, seed=1)


def check(df, **kw):
    args = dict(min_records=50, max_records=10000, max_text_chars=1000, min_per_class=5)
    args.update(kw)
    return validate_dataframe(df, **args)


def test_generate_shape_labels_and_determinism():
    df = good(500)
    assert len(df) == 500 and set(df["label"]) == set(LABELS)
    pd.testing.assert_frame_equal(generate_notes(50, 3), generate_notes(50, 3))


def test_generate_rejects_zero():
    with pytest.raises(DataValidationError):
        generate_notes(0)


def test_valid_passes():
    assert len(check(good())) == 300


def test_labels_are_normalised():
    df = good()
    df["label"] = df["label"].str.upper() + " "
    assert set(check(df)["label"]) == set(LABELS)


def test_text_is_stripped():
    df = good()
    df["text"] = "  " + df["text"] + "  "
    assert not check(df)["text"].str.startswith(" ").any()


def test_empty_dataframe():
    with pytest.raises(DataValidationError):
        check(pd.DataFrame())


def test_missing_column():
    with pytest.raises(DataValidationError, match="Missing"):
        check(good().drop(columns=["label"]))


def test_too_few_rows():
    with pytest.raises(DataValidationError, match="at least"):
        check(good(), min_records=1000)


def test_too_many_rows():
    with pytest.raises(DataValidationError, match="Too many"):
        check(good(), max_records=100)


def test_nan_text():
    df = good()
    df.loc[0, "text"] = np.nan
    with pytest.raises(DataValidationError, match="missing"):
        check(df)


def test_non_string_text():
    df = good().astype({"text": object})
    df.loc[0, "text"] = 12345
    with pytest.raises(DataValidationError, match="strings"):
        check(df)


def test_whitespace_only_text():
    df = good()
    df.loc[0, "text"] = "   "
    with pytest.raises(DataValidationError, match="empty"):
        check(df)


def test_text_too_long():
    df = good()
    df.loc[0, "text"] = "x" * 5000
    with pytest.raises(DataValidationError, match="longer"):
        check(df)


def test_nan_label():
    df = good()
    df.loc[0, "label"] = np.nan
    with pytest.raises(DataValidationError, match="missing"):
        check(df)


def test_unknown_label():
    df = good()
    df.loc[0, "label"] = "angry"
    with pytest.raises(DataValidationError, match="Unknown"):
        check(df)


def test_class_missing():
    df = good()
    df = df[df["label"] != "neutral"]
    with pytest.raises(DataValidationError, match="neutral"):
        check(df, min_records=10)


def test_class_too_rare():
    df = good()
    idx = df.index[df["label"] == "positive"][3:]
    df.loc[idx, "label"] = "negative"
    with pytest.raises(DataValidationError, match="positive"):
        check(df)


def test_unicode_and_emoji_text_ok():
    df = good()
    df.loc[0, "text"] = "बहुत अच्छा 😀 great deal"
    assert len(check(df)) == 300


def test_csv_roundtrip(tmp_path):
    p = tmp_path / "d.csv"
    good().to_csv(p, index=False)
    assert len(check(load_csv(p, 10))) == 300


def test_csv_blank_text_is_caught(tmp_path):
    df = good()
    df.loc[0, "text"] = ""
    p = tmp_path / "d.csv"
    df.to_csv(p, index=False)
    with pytest.raises(DataValidationError, match="empty"):
        check(load_csv(p, 10))


def test_csv_missing_file(tmp_path):
    with pytest.raises(DataValidationError, match="not found"):
        load_csv(tmp_path / "x.csv", 10)


def test_csv_wrong_extension(tmp_path):
    p = tmp_path / "d.txt"
    p.write_text("text,label\n")
    with pytest.raises(DataValidationError, match=".csv"):
        load_csv(p, 10)


def test_csv_empty_file(tmp_path):
    p = tmp_path / "d.csv"
    p.write_text("")
    with pytest.raises(DataValidationError):
        load_csv(p, 10)


def test_csv_too_big(tmp_path):
    p = tmp_path / "d.csv"
    good().to_csv(p, index=False)
    with pytest.raises(DataValidationError, match="limit"):
        load_csv(p, 0.000001)

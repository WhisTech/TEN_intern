import dataclasses

import pytest

from portal.config import Settings
from portal.errors import ModelError, ValidationError
from portal.generation import (
    AttendanceRecord,
    build_hf_pipeline,
    csv_safe,
    generate_notices,
    make_records,
    sanitize,
    status_for,
    validate_records,
    write_notices_csv,
)

S = dataclasses.replace(Settings(), gen_backend="stub")


def test_status_boundaries():
    assert [status_for(p) for p in (100, 90, 89.9, 75, 74.9, 60, 59.9, 0)] == [
        "excellent", "excellent", "good", "good", "at risk", "at risk", "critical", "critical",
    ]


@pytest.mark.parametrize(
    "bad",
    [
        [],
        "x",
        [AttendanceRecord("A1", 5, 0)],  # total 0
        [AttendanceRecord("A1", 11, 10)],  # present > total
        [AttendanceRecord("A1", -1, 10)],  # negative
        [AttendanceRecord("A 1; DROP", 1, 10)],  # bad id
        [AttendanceRecord("A1", 1, 10), AttendanceRecord("A1", 2, 10)],  # duplicate
        [AttendanceRecord("A1", 1.5, 10)],  # not int
        [AttendanceRecord("A1", 1, 999)],  # too many days
    ],
)
def test_bad_records_rejected(bad):
    with pytest.raises(ValidationError):
        validate_records(bad)


def test_fan_out_uses_few_prompts():
    recs = make_records(2000, 1)
    notices, stats = generate_notices(recs, S)
    assert len(notices) == 2000 and stats["unique_prompts"] < 40
    assert notices[0]["student_id"] == recs[0].student_id


def test_pipeline_is_called_once_with_unique_prompts():
    calls = []

    def fake(prompts, **kw):
        calls.append(list(prompts))
        return [[{"generated_text": f"msg{i}"}] for i, _ in enumerate(prompts)]

    notices, stats = generate_notices(make_records(500, 3), S, fake)
    assert len(calls) == 1 and len(calls[0]) == stats["unique_prompts"] == len(set(calls[0]))
    assert all(n["notice"].startswith("msg") for n in notices)


def test_dict_shaped_output_is_supported():
    notices, _ = generate_notices([AttendanceRecord("A1", 9, 10)], S, lambda p, **k: [{"generated_text": "hi"}])
    assert notices[0]["notice"] == "hi"


def test_wrong_output_count_and_shape_and_crash():
    recs = [AttendanceRecord("A1", 9, 10)]
    with pytest.raises(ModelError):
        generate_notices(recs, S, lambda p, **k: [])
    with pytest.raises(ModelError):
        generate_notices(recs, S, lambda p, **k: [[{"oops": 1}]])
    with pytest.raises(ModelError):
        generate_notices(recs, S, lambda p, **k: 1 / 0)


def test_sanitize_and_csv_injection():
    assert sanitize("a\x00b\x07\n\n  c") == "ab c"
    assert len(sanitize("x" * 5000)) == 300
    assert sanitize("   ") != ""
    assert csv_safe("=cmd|' /C calc'!A0").startswith("'=")
    assert csv_safe("hello") == "hello"


def test_csv_written(tmp_path):
    notices, _ = generate_notices(make_records(10, 1), S)
    write_notices_csv(notices, tmp_path / "n.csv")
    assert len((tmp_path / "n.csv").read_text().splitlines()) == 11


def test_csv_unwritable_path(tmp_path):
    from portal.errors import DataError

    blocker = tmp_path / "file"
    blocker.write_text("x")
    with pytest.raises(DataError):
        write_notices_csv([], blocker / "sub" / "n.csv")


def test_real_hf_pipeline_with_local_tiny_model(tiny_hf_model):
    """Exercises the REAL transformers pipeline (offline, tiny random model)."""
    s = dataclasses.replace(Settings(), hf_model=tiny_hf_model, max_new_tokens=5, gen_batch_size=4)
    notices, stats = generate_notices(make_records(50, 2), s, build_hf_pipeline(s))
    assert len(notices) == 50 and stats["unique_prompts"] >= 1
    assert all(isinstance(n["notice"], str) and n["notice"] for n in notices)


def test_missing_model_gives_clean_error():
    s = dataclasses.replace(Settings(), hf_model="definitely/not-a-real-model-xyz", hf_revision="main")
    import os

    os.environ["HF_HUB_OFFLINE"] = "1"
    try:
        with pytest.raises(ModelError):
            build_hf_pipeline(s)
    finally:
        os.environ.pop("HF_HUB_OFFLINE", None)

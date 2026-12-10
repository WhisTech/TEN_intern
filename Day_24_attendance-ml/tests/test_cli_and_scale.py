import json
import time

import pytest

from portal.cli import main


def test_cli_all_small(tmp_path, monkeypatch):
    monkeypatch.setenv("PORTAL_OUTPUT_DIR", str(tmp_path))
    monkeypatch.setenv("PORTAL_EPOCHS", "1")
    assert main(["all", "--synthetic", "--stub", "--records", "300"]) == 0
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["mlp"]["records_processed"] == 300 and summary["generation"]["records_processed"] == 300
    assert "mlp_train" in summary["timings_seconds"]


@pytest.mark.parametrize(
    "argv, env, code",
    [
        (["mlp", "--records", "0"], {}, 2),
        (["mlp", "--records", "5", "--synthetic"], {"PORTAL_MAX_RECORDS": "2"}, 2),
        (["mlp", "--synthetic"], {"PORTAL_EPOCHS": "zero"}, 2),
        (["generate", "--stub"], {"PORTAL_BUCKET_SIZE": "-1"}, 2),
    ],
)
def test_cli_error_exit_codes(argv, env, code, monkeypatch, tmp_path):
    monkeypatch.setenv("PORTAL_OUTPUT_DIR", str(tmp_path))
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    assert main(argv) == code


def test_unknown_task_exits():
    with pytest.raises(SystemExit):
        main(["nonsense"])


def test_60k_records_end_to_end_and_timed(tmp_path, monkeypatch):
    """Day-24 requirement: 60,000 records, timing recorded, and a generous time budget."""
    monkeypatch.setenv("PORTAL_OUTPUT_DIR", str(tmp_path))
    monkeypatch.setenv("PORTAL_EPOCHS", "1")
    start = time.perf_counter()
    assert main(["all", "--synthetic", "--stub", "--records", "60000"]) == 0
    elapsed = time.perf_counter() - start
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["mlp"]["records_processed"] == 60_000
    assert summary["generation"]["records_processed"] == 60_000
    assert len((tmp_path / "notices.csv").read_text().splitlines()) == 60_001
    assert elapsed < 120, f"60k run too slow: {elapsed:.1f}s"

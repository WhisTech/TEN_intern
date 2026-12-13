import json

from fintrack_reg.cli import main
from fintrack_reg.data import generate_data


def test_happy_path_writes_outputs(tmp_path):
    code = main(["--n-records", "500", "--output-dir", str(tmp_path)])
    assert code == 0
    runs = list(tmp_path.glob("run_*"))
    assert len(runs) == 1
    assert {p.name for p in runs[0].iterdir()} == {"metrics.json", "report.md", "model.joblib"}
    data = json.loads((runs[0] / "metrics.json").read_text())
    assert data["n_records"] == 500
    assert "total" in data["timings_seconds"]


def test_two_runs_never_overwrite(tmp_path):
    assert main(["--n-records", "200", "--output-dir", str(tmp_path)]) == 0
    assert main(["--n-records", "200", "--output-dir", str(tmp_path)]) == 0
    assert len(list(tmp_path.glob("run_*"))) == 2


def test_missing_input_file_returns_2(tmp_path, capsys):
    code = main(["--input", str(tmp_path / "nope.csv"), "--output-dir", str(tmp_path)])
    assert code == 2
    assert "ERROR" in capsys.readouterr().err


def test_bad_config_returns_2(tmp_path):
    assert main(["--n-records", "3", "--output-dir", str(tmp_path)]) == 2


def test_csv_input(tmp_path):
    csv = tmp_path / "in.csv"
    generate_data(300, 1).to_csv(csv, index=False)
    out = tmp_path / "out"
    assert main(["--input", str(csv), "--output-dir", str(out)]) == 0


def test_output_path_is_a_file_returns_2(tmp_path):
    f = tmp_path / "afile"
    f.write_text("x")
    assert main(["--n-records", "100", "--output-dir", str(f)]) == 2

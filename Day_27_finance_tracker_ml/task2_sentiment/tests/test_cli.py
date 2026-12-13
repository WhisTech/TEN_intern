import json

from fintrack_sent.cli import main
from fintrack_sent.data import generate_notes


def test_happy_path_both_models(tmp_path):
    assert main(["--n-records", "600", "--output-dir", str(tmp_path)]) == 0
    runs = list(tmp_path.glob("run_*"))
    assert len(runs) == 1
    assert {p.name for p in runs[0].iterdir()} == {
        "metrics.json", "report.md", "model_svm.joblib", "model_tree.joblib"}
    data = json.loads((runs[0] / "metrics.json").read_text())
    assert data["n_records"] == 600
    assert "svm_fit" in data["timings_seconds"] and "total" in data["timings_seconds"]


def test_single_model_flag(tmp_path):
    assert main(["--model", "tree", "--n-records", "400", "--output-dir", str(tmp_path)]) == 0
    run = next(tmp_path.glob("run_*"))
    assert (run / "model_tree.joblib").exists() and not (run / "model_svm.joblib").exists()


def test_two_runs_never_overwrite(tmp_path):
    for _ in range(2):
        assert main(["--model", "svm", "--n-records", "300", "--output-dir", str(tmp_path)]) == 0
    assert len(list(tmp_path.glob("run_*"))) == 2


def test_missing_input_returns_2(tmp_path, capsys):
    assert main(["--input", str(tmp_path / "no.csv"), "--output-dir", str(tmp_path)]) == 2
    assert "ERROR" in capsys.readouterr().err


def test_bad_config_returns_2(tmp_path):
    assert main(["--n-records", "3", "--output-dir", str(tmp_path)]) == 2


def test_csv_input(tmp_path):
    csv = tmp_path / "in.csv"
    generate_notes(400, 1).to_csv(csv, index=False)
    assert main(["--input", str(csv), "--model", "svm", "--output-dir", str(tmp_path / "o")]) == 0


def test_bad_labels_in_csv_returns_2(tmp_path):
    df = generate_notes(400, 1)
    df.loc[0, "label"] = "meh"
    csv = tmp_path / "in.csv"
    df.to_csv(csv, index=False)
    assert main(["--input", str(csv), "--output-dir", str(tmp_path / "o")]) == 2


def test_output_path_is_a_file_returns_2(tmp_path):
    f = tmp_path / "afile"
    f.write_text("x")
    assert main(["--n-records", "300", "--model", "svm", "--output-dir", str(f)]) == 2

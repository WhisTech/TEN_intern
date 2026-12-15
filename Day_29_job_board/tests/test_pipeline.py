import json
from job_board.pipeline import run_pipeline

def test_pipeline_creates_report(tmp_path):
    csv_path = tmp_path / "jobs.csv"
    report_path = tmp_path / "report.json"
    report = run_pipeline(records=250, seed=2, output_csv=str(csv_path), report_json=str(report_path), batch_size=50)
    assert csv_path.exists()
    assert report_path.exists()
    assert report["records_processed"] == 250
    assert report["feature_matrix_shape"] == [250, 5]
    assert json.loads(report_path.read_text())["records_processed"] == 250

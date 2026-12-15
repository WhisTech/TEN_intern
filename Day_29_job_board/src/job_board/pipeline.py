"""Orchestrate generation, validation, NumPy operations, and reporting."""
from pathlib import Path
import json
import platform
import time
import numpy as np
import pandas as pd
from . import __version__
from .data import generate_jobs, read_jobs_csv, write_jobs_csv
from .validation import validate_jobs
from .numpy_features import build_feature_matrix, calculate_ranking_signal


def run_pipeline(records: int = 85000, seed: int = 29, output_csv: str = "data/jobs.csv", report_json: str = "data/pipeline_report.json", batch_size: int = 10000, input_csv: str | None = None) -> dict:
    total_start = time.perf_counter()
    timings = {}
    if input_csv:
        start = time.perf_counter()
        frame = read_jobs_csv(input_csv)
        timings["input_load_seconds"] = round(time.perf_counter() - start, 6)
    else:
        start = time.perf_counter()
        frame = generate_jobs(records, seed)
        write_jobs_csv(frame, output_csv, batch_size)
        timings["generation_and_csv_write_seconds"] = round(time.perf_counter() - start, 6)
    start = time.perf_counter()
    validate_jobs(frame)
    timings["validation_seconds"] = round(time.perf_counter() - start, 6)
    start = time.perf_counter()
    matrix = build_feature_matrix(frame)
    scores = calculate_ranking_signal(matrix)
    timings["numpy_calculations_seconds"] = round(time.perf_counter() - start, 6)
    total_seconds = round(time.perf_counter() - total_start, 6)
    report = {
        "project": "Job Board Platform Day 29",
        "records_processed": int(len(frame)),
        "seed": int(seed) if not input_csv else None,
        "feature_matrix_shape": list(matrix.shape),
        "score_summary": {"min": float(scores.min()), "mean": float(scores.mean()), "max": float(scores.max())},
        "timings_seconds": {**timings, "total_seconds": total_seconds},
        "runtime": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__, "platform": platform.platform()},
        "note": "Timings are measured on the machine running this command. Ranking signal is illustrative only.",
    }
    report_path = Path(report_json)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report

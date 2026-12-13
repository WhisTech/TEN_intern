"""Writes results to a NEW timestamped folder. Existing runs are never overwritten."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import joblib

from .errors import FinTrackError


def create_run_dir(base) -> Path:
    base = Path(base)
    if base.exists() and not base.is_dir():
        raise FinTrackError(f"Output path exists and is not a directory: {base}")
    base.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    for attempt in range(100):
        name = f"run_{stamp}" + (f"_{attempt}" if attempt else "")
        run_dir = base / name
        try:
            run_dir.mkdir(exist_ok=False)  # exist_ok=False -> never reuse a folder
            return run_dir
        except FileExistsError:
            continue
    raise FinTrackError("Could not create a unique output folder")


def _report_md(summary: dict) -> str:
    r, t = summary["results"], summary["timings_seconds"]
    lines = [
        "# Housing price regression - run report",
        "",
        f"- Records: **{summary['n_records']}** "
        f"(train {r['n_train']}, test {r['n_test']})",
        f"- Data source: {summary['data_source']}",
        "",
        "## Test metrics",
        "",
        "| Model | MSE | RMSE | MAE | R2 |",
        "|---|---|---|---|---|",
        "| LinearRegression | {mse:.4f} | {rmse:.4f} | {mae:.4f} | {r2:.4f} |".format(**r["test"]),
        "| Mean baseline | {mse:.4f} | {rmse:.4f} | {mae:.4f} | {r2:.4f} |".format(
            **r["baseline_mean_predictor"]
        ),
        "",
        "## Timings (seconds)",
        "",
        "| Step | Seconds |",
        "|---|---|",
    ]
    lines += [f"| {k} | {v} |" for k, v in t.items()]
    return "\n".join(lines) + "\n"


def write_outputs(run_dir: Path, summary: dict, model) -> None:
    (run_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (run_dir / "report.md").write_text(_report_md(summary), encoding="utf-8")
    joblib.dump(model, run_dir / "model.joblib")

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
            run_dir.mkdir(exist_ok=False)  # never reuse a folder
            return run_dir
        except FileExistsError:
            continue
    raise FinTrackError("Could not create a unique output folder")


def _report_md(summary: dict) -> str:
    r, t = summary["results"], summary["timings_seconds"]
    lines = [
        "# Sentiment classification - run report",
        "",
        f"- Records: **{summary['n_records']}** (train {r['n_train']}, test {r['n_test']})",
        f"- Data source: {summary['data_source']}",
        f"- Majority-class baseline accuracy: {r['baseline_majority_class_accuracy']:.4f}",
        "",
        "## Models",
        "",
        "| Model | Accuracy | Macro F1 | Fit (s) | Predict (s) |",
        "|---|---|---|---|---|",
    ]
    for kind, m in r["models"].items():
        lines.append(
            f"| {kind} | {m['accuracy']:.4f} | {m['macro_f1']:.4f} | "
            f"{t.get(kind + '_fit')} | {t.get(kind + '_predict')} |"
        )
    lines += ["", "## All timings (seconds)", "", "| Step | Seconds |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in t.items()]
    return "\n".join(lines) + "\n"


def write_outputs(run_dir: Path, summary: dict, models: dict) -> None:
    (run_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (run_dir / "report.md").write_text(_report_md(summary), encoding="utf-8")
    for kind, model in models.items():
        joblib.dump(model, run_dir / f"model_{kind}.joblib")

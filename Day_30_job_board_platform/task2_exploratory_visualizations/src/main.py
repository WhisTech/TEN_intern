import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd

from .config_loader import load_settings, resolve_safe_path
from .data_generator import generate_job_board_dataset
from .exceptions import VisualizationPipelineError
from .timer import PipelineTimer
from .validators import validate_visualization_input
from .visualizer import generate_all_charts

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("jobboard.visualizations")


def run_pipeline(config_rel_path: str = "config/settings.json", regenerate: bool = True) -> dict:
    project_root = Path(__file__).resolve().parent.parent
    timer = PipelineTimer()

    with timer.measure("1_load_config"):
        cfg = load_settings(Path(config_rel_path), project_root)

    num_records = int(cfg["data"]["num_records"])
    seed = int(cfg["project"]["random_seed"])
    raw_path = resolve_safe_path(project_root, cfg["data"]["raw_path"])
    charts_dir = resolve_safe_path(project_root, cfg["data"]["charts_dir"])
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    charts_dir.mkdir(parents=True, exist_ok=True)

    if regenerate or not raw_path.exists():
        with timer.measure("2_generate_raw_dataset", records=num_records):
            df_raw = generate_job_board_dataset(num_records=num_records, seed=seed)
            df_raw.to_csv(raw_path, index=False)
    else:
        with timer.measure("2_load_raw_dataset", records=num_records):
            df_raw = pd.read_csv(raw_path)

    with timer.measure("3_validate_inputs", records=len(df_raw)):
        val_summary = validate_visualization_input(df_raw, cfg)

    with timer.measure("4_render_and_save_charts", records=len(df_raw)):
        charts = generate_all_charts(df_raw, charts_dir, cfg)

    timing_report = timer.summary()
    report = {
        "validation": val_summary,
        "charts_generated": charts,
        "timings": timing_report,
    }
    report_path = resolve_safe_path(project_root, "artifacts/timings_report.json")
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("Visualization pipeline completed in %.4fs | Charts: %s", timing_report["total_duration_sec"], charts)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Job Board Platform Exploratory Visualizations Pipeline")
    parser.add_argument("--config", default="config/settings.json", help="Relative path to YAML config")
    parser.add_argument("--no-regenerate", action="store_true", help="Reuse existing raw CSV if present")
    args = parser.parse_args()
    try:
        report = run_pipeline(config_rel_path=args.config, regenerate=not args.no_regenerate)
        print(json.dumps(report["timings"], indent=2))
        return 0
    except VisualizationPipelineError as exc:
        logger.error("Visualization pipeline failed: %s", exc)
        return 2
    except Exception as exc:
        logger.exception("Unexpected failure: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())

import argparse
import json
import logging
import sys
from pathlib import Path
import numpy as np
import pandas as pd

from .config_loader import load_settings, resolve_safe_path
from .data_generator import generate_job_board_dataset
from .exceptions import PipelineError
from .preprocessor import clean_and_engineer_features, split_and_encode
from .timer import PipelineTimer
from .validators import validate_input_dataframe

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("jobboard.preprocessing")


def run_pipeline(config_rel_path: str = "config/settings.json", regenerate: bool = True) -> dict:
    project_root = Path(__file__).resolve().parent.parent
    timer = PipelineTimer()

    with timer.measure("1_load_config"):
        cfg = load_settings(Path(config_rel_path), project_root)

    num_records = int(cfg["data"]["num_records"])
    seed = int(cfg["project"]["random_seed"])
    raw_path = resolve_safe_path(project_root, cfg["data"]["raw_path"])
    out_dir = resolve_safe_path(project_root, cfg["data"]["output_dir"])
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    if regenerate or not raw_path.exists():
        with timer.measure("2_generate_raw_dataset", records=num_records):
            df_raw = generate_job_board_dataset(num_records=num_records, seed=seed)
            df_raw.to_csv(raw_path, index=False)
    else:
        with timer.measure("2_load_raw_dataset", records=num_records):
            df_raw = pd.read_csv(raw_path)

    with timer.measure("3_validate_inputs", records=len(df_raw)):
        val_summary = validate_input_dataframe(df_raw, cfg)

    with timer.measure("4_clean_outliers_and_engineer", records=len(df_raw)):
        cleaned_df, clean_stats = clean_and_engineer_features(df_raw, cfg)

    with timer.measure("5_split_and_encode", records=len(cleaned_df)):
        splits, _ = split_and_encode(cleaned_df, cfg)

    with timer.measure("6_save_processed_artifacts", records=len(cleaned_df)):
        np.savez_compressed(
            out_dir / "processed_splits.npz",
            X_train=splits.X_train,
            X_val=splits.X_val,
            X_test=splits.X_test,
            y_train=splits.y_train,
            y_val=splits.y_val,
            y_test=splits.y_test,
            feature_names=np.array(splits.feature_names, dtype=object),
        )
        cleaned_df.to_csv(out_dir / "cleaned_job_postings.csv", index=False)

    timing_report = timer.summary()
    report = {
        "validation": val_summary,
        "cleaning": clean_stats,
        "splits": splits.stats,
        "timings": timing_report,
    }
    report_path = resolve_safe_path(project_root, "artifacts/timings_report.json")
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("Pipeline completed in %.4fs | Output: %s", timing_report["total_duration_sec"], out_dir)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Job Board Platform Pandas Pre-processing Pipeline")
    parser.add_argument("--config", default="config/settings.json", help="Relative path to YAML config")
    parser.add_argument("--no-regenerate", action="store_true", help="Reuse existing raw CSV if present")
    args = parser.parse_args()
    try:
        report = run_pipeline(config_rel_path=args.config, regenerate=not args.no_regenerate)
        print(json.dumps(report["timings"], indent=2))
        return 0
    except PipelineError as exc:
        logger.error("Pipeline failed: %s", exc)
        return 2
    except Exception as exc:
        logger.exception("Unexpected failure: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())

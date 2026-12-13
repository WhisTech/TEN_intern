import argparse
import json
import platform
import time
from pathlib import Path

import pandas as pd
import sklearn
from src.data_generator import save_sample
from src.preprocessing import clean_data, split_and_encode
from src.visualizations import create_visualizations


def main():
    parser = argparse.ArgumentParser(description="Day 26 finance tracker preprocessing + EDA")
    parser.add_argument("--input", help="Path to an existing transaction CSV; default generates sample data")
    parser.add_argument("--rows", type=int, help="Override generated row count")
    parser.add_argument("--config", default="config/settings.json")
    args = parser.parse_args()
    config_path = Path(args.config)
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    output = Path(config.get("output_dir", "outputs"))
    processed = output / "processed"
    charts = output / "charts"
    processed.mkdir(parents=True, exist_ok=True); charts.mkdir(parents=True, exist_ok=True)

    timings = {}
    if args.input:
        input_path = Path(args.input)
        if not input_path.is_file():
            raise FileNotFoundError(f"Input CSV not found: {input_path}")
        raw = pd.read_csv(input_path)
    else:
        input_path = Path(config.get("input_path", "data/sample_transactions.csv"))
        t = time.perf_counter()
        raw = save_sample(input_path, args.rows or int(config["n_rows"]), int(config["random_state"]))
        timings["generation_seconds"] = round(time.perf_counter() - t, 4)

    t = time.perf_counter()
    cleaned = clean_data(raw)
    cleaned.to_csv(processed / "cleaned_transactions.csv", index=False)
    _train, _test, X_train, X_test, y_train, y_test, bounds = split_and_encode(
        cleaned, float(config["test_size"]), int(config["random_state"]),
        float(config["outlier_lower_quantile"]), float(config["outlier_upper_quantile"])
    )
    X_train.assign(target=y_train).to_csv(processed / "train_encoded.csv", index=False)
    X_test.assign(target=y_test).to_csv(processed / "test_encoded.csv", index=False)
    timings["preprocessing_seconds"] = round(time.perf_counter() - t, 4)

    t = time.perf_counter()
    chart_paths = create_visualizations(cleaned, charts)
    timings["visualization_seconds"] = round(time.perf_counter() - t, 4)
    timings["total_seconds"] = round(sum(timings.values()), 4)

    report = {
        "requested_rows": len(raw), "generated_or_input_rows": len(raw),
        "cleaned_rows": len(cleaned), "train_rows": len(X_train),
        "test_rows": len(X_test), "encoded_feature_count": int(X_train.shape[1]),
        "outlier_bounds_fit_on_train": bounds, "timings": timings,
        "environment": {"python": platform.python_version(), "pandas": pd.__version__,
                        "scikit_learn": sklearn.__version__},
        "charts": chart_paths
    }
    (output / "benchmark.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print("\nCompleted. See outputs/ for processed data, charts, and benchmark.json.")

if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileNotFoundError, pd.errors.ParserError, json.JSONDecodeError) as exc:
        raise SystemExit(f"ERROR: {exc}")

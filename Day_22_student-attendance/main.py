
import json
import time
import tracemalloc

from config.settings import (
    CHARTS_DIR,
    DATA_DIR,
    RANDOM_SEED,
    RECORD_COUNT,
    REPORTS_DIR,
    create_directories,
)
from src.data_generator import generate_data
from src.preprocessing import preprocess_data, validate_data
from src.visualizations import create_visualizations


def main():
    create_directories()
    tracemalloc.start()
    start = time.perf_counter()

    raw = generate_data(RECORD_COUNT, RANDOM_SEED)
    validate_data(raw)
    raw.to_csv(DATA_DIR / "attendance_raw.csv", index=False)

    train, test, summary = preprocess_data(raw)
    train.to_csv(DATA_DIR / "train_processed.csv", index=False)
    test.to_csv(DATA_DIR / "test_processed.csv", index=False)

    charts = create_visualizations(raw, CHARTS_DIR)

    elapsed = time.perf_counter() - start
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    summary["charts_saved"] = charts
    summary["runtime_seconds"] = round(elapsed, 4)
    summary["peak_traced_memory_mb"] = round(peak / (1024 * 1024), 2)
    summary["timing_note"] = "Measured on the current machine; results vary by hardware."

    (REPORTS_DIR / "preprocessing_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    (REPORTS_DIR / "benchmark.json").write_text(
        json.dumps({
            "records_processed": len(raw),
            "runtime_seconds": round(elapsed, 4),
            "peak_traced_memory_mb": round(peak / (1024 * 1024), 2),
        }, indent=2), encoding="utf-8"
    )

    print("=" * 55)
    print("STUDENT ATTENDANCE PORTAL — DAY 22")
    print(f"Records processed : {len(raw):,}")
    print(f"Train rows        : {len(train):,}")
    print(f"Test rows         : {len(test):,}")
    print(f"Encoded features  : {train.shape[1] - 1}")
    print(f"Runtime           : {elapsed:.4f} seconds")
    print(f"Peak memory       : {peak / (1024 * 1024):.2f} MB")
    print(f"Charts saved      : {len(charts)}")
    print("=" * 55)

if __name__ == "__main__":
    main()


import json
import time
import tracemalloc

import joblib
from config.settings import DATA_DIR, RECORD_COUNT, REPORTS_DIR, SEED, create_dirs
from src.data_generator import generate_data, validate_data
from src.models import train_regression, train_sentiment


def main():
    create_dirs()
    tracemalloc.start()
    start = time.perf_counter()
    df = generate_data(RECORD_COUNT, SEED)
    validate_data(df)
    df.to_csv(DATA_DIR / "student_records.csv", index=False)

    reg_model, reg_metrics, reg_predictions = train_regression(df)
    text_model, text_metrics, text_predictions = train_sentiment(df)

    reg_predictions.to_csv(REPORTS_DIR / "regression_predictions.csv", index=False)
    text_predictions.to_csv(REPORTS_DIR / "sentiment_predictions.csv", index=False)
    (REPORTS_DIR / "regression_metrics.json").write_text(json.dumps(reg_metrics, indent=2), encoding="utf-8")
    (REPORTS_DIR / "sentiment_metrics.json").write_text(json.dumps(text_metrics, indent=2), encoding="utf-8")
    joblib.dump(reg_model, REPORTS_DIR / "regression_model.joblib")
    joblib.dump(text_model, REPORTS_DIR / "sentiment_pipeline.joblib")

    elapsed = time.perf_counter() - start
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    (REPORTS_DIR / "benchmark.json").write_text(json.dumps({
        "records_processed": len(df),
        "runtime_seconds": round(elapsed, 4),
        "peak_traced_memory_mb": round(peak / 1048576, 2),
        "note": "Measured on the machine running this project; timings vary by hardware."
    }, indent=2), encoding="utf-8")

    print("DAY 23 — STUDENT ATTENDANCE PORTAL")
    print(f"Records: {len(df):,}")
    print(f"Regression MSE: {reg_metrics['mse']:.4f}")
    print(f"Regression RMSE: {reg_metrics['rmse']:.4f}")
    print(f"Regression R2: {reg_metrics['r2']:.4f}")
    print(f"Sentiment accuracy: {text_metrics['accuracy']:.4f}")
    print(f"Runtime: {elapsed:.3f} seconds")
    print(f"Peak traced memory: {peak / 1048576:.2f} MB")

if __name__ == "__main__":
    main()

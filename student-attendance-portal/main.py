
from __future__ import annotations

import json
import time
import tracemalloc
from datetime import date

import numpy as np
from config.settings import (
    DATA_DIR,
    NUM_DAYS,
    NUM_STUDENTS,
    NUM_SUBJECTS,
    RANDOM_SEED,
    REPORTS_DIR,
    SUBJECT_WEIGHTS,
    SUBJECTS,
    TARGET_RECORDS,
    ensure_directories,
)
from src.attendance import (
    attendance_summary,
    generate_attendance_data,
    validate_attendance_data,
)
from src.calculations import (
    attendance_vector,
    build_attendance_tensor,
    rotate_2d,
    tensor_subject_attendance,
    weighted_subject_scores,
)


def main() -> None:
    ensure_directories()
    tracemalloc.start()
    start = time.perf_counter()

    df = generate_attendance_data(
        n_records=TARGET_RECORDS,
        seed=RANDOM_SEED,
        n_students=NUM_STUDENTS,
        subjects=SUBJECTS,
        start_date=date(2026, 1, 1),
        n_days=NUM_DAYS,
    )
    validate_attendance_data(df)

    summary = attendance_summary(df)
    df.to_csv(DATA_DIR / "attendance_records.csv", index=False)
    summary["student_summary"].to_csv(REPORTS_DIR / "student_summary.csv", index=False)
    summary["subject_summary"].to_csv(REPORTS_DIR / "subject_summary.csv", index=False)

    # NumPy vector calculations on all generated records.
    binary = attendance_vector(df["status"].to_numpy())
    record_attendance_rate = float(binary.mean() * 100)

    # Dot product: subject-wise attended counts multiplied by configurable weights.
    subject_counts = (
        df.assign(attended=binary)
        .groupby("subject")["attended"]
        .sum()
        .reindex(SUBJECTS, fill_value=0)
        .to_numpy()
    )
    weighted_score = float(weighted_subject_scores(
        subject_counts, np.asarray(SUBJECT_WEIGHTS)
    ))

    # Linear algebra transformation example.
    sample_points = np.array([[1, 0], [0, 1], [1, 1]], dtype=float)
    rotated_points = rotate_2d(sample_points, 45)

    # 3D array demonstration using all 45,000 records.
    # Sort by the intended axis order before reshaping to students × subjects × days.
    ordered = df.copy()
    ordered["subject"] = __import__("pandas").Categorical(
        ordered["subject"], categories=SUBJECTS, ordered=True
    )
    ordered = ordered.sort_values(["student_id", "subject", "date"])
    tensor_values = attendance_vector(ordered["status"].to_numpy())
    tensor = build_attendance_tensor(
        tensor_values, NUM_STUDENTS, NUM_SUBJECTS, NUM_DAYS
    )
    tensor_subject_rates = tensor_subject_attendance(tensor)

    elapsed = time.perf_counter() - start
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    benchmark = {
        "records_processed": (len(df)),
        "overall_attendance_percentage": round(float(summary["overall_attendance_percentage"]), 2),
        "numpy_record_attendance_percentage": round(record_attendance_rate, 2),
        "weighted_subject_dot_product": round(weighted_score, 2),
        "rotation_matrix_result": rotated_points.round(4).tolist(),
        "tensor_shape": list(tensor.shape),
        "tensor_subject_attendance_percentages": tensor_subject_rates.round(2).tolist(),
        "runtime_seconds": round(elapsed, 4),
        "peak_traced_memory_mb": round(peak_bytes / (1024 * 1024), 2),
        "note": "Measured on the machine running this script; results vary by hardware."
    }
    (REPORTS_DIR / "benchmark.json").write_text(
        json.dumps(benchmark, indent=4), encoding="utf-8"
    )

    print("=" * 60)
    print("STUDENT ATTENDANCE PORTAL — DAY 21")
    print("=" * 60)
    print(f"Records processed       : {len(df):,}")
    print(f"Overall attendance      : {benchmark['overall_attendance_percentage']}%")
    print(f"NumPy attendance rate   : {record_attendance_rate:.2f}%")
    print(f"Weighted dot product    : {weighted_score:.2f}")
    print(f"Tensor shape            : {tensor.shape}")
    print(f"Runtime                 : {elapsed:.4f} seconds")
    print(f"Peak traced memory      : {peak_bytes / (1024 * 1024):.2f} MB")
    print(f"Reports saved in        : {REPORTS_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()

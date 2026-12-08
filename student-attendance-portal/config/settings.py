
"""Central configuration for the Student Attendance Portal."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
REPORTS_DIR = PROJECT_ROOT / "reports"

TARGET_RECORDS = 45_000
RANDOM_SEED = 42
NUM_STUDENTS = 1_500
NUM_SUBJECTS = 5
NUM_DAYS = 6

SUBJECTS = ["MAT101", "PHY101", "CHE101", "CSE101", "ENG101"]
ATTENDANCE_STATUSES = ["Present", "Absent", "Late"]
STATUS_PROBABILITIES = [0.78, 0.17, 0.05]

# Weights are illustrative, configurable values for the dot-product demo.
SUBJECT_WEIGHTS = [1.0, 1.1, 0.9, 1.2, 0.8]

def ensure_directories() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

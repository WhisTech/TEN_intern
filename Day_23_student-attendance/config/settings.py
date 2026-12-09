from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
REPORTS_DIR = ROOT / "reports"
RECORD_COUNT = 55_000
SEED = 42
TEST_SIZE = 0.20
REGRESSION_FEATURES = [
    "total_classes", "late_count", "commute_minutes",
    "prior_gpa", "study_hours", "participation_score"
]

def create_dirs():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

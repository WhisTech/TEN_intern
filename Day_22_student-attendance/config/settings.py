
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
REPORTS_DIR = ROOT_DIR / "reports"
CHARTS_DIR = REPORTS_DIR / "charts"

RECORD_COUNT = 50_000
RANDOM_SEED = 42
TEST_SIZE = 0.20
OUTLIER_IQR_FACTOR = 1.5

NUMERIC_FEATURES = ["total_classes", "late_count", "commute_minutes", "prior_gpa"]
CATEGORICAL_FEATURES = ["department", "year", "course_type"]
TARGET_COLUMN = "at_risk"

def create_directories():
    for folder in (DATA_DIR, REPORTS_DIR, CHARTS_DIR):
        folder.mkdir(parents=True, exist_ok=True)

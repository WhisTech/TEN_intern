from pathlib import Path

# All paths are resolved relative to this file's project root, never the shell's
# current working directory.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
REPORTS_DIR = PROJECT_ROOT / "reports"
DELIVERIES_CSV = DATA_DIR / "deliveries.csv"
REVIEWS_CSV = DATA_DIR / "reviews.csv"

RANDOM_STATE = 42
N_RECORDS = 35_000
TEST_SIZE = 0.20

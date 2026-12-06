# Food Delivery Tracker — Day 19

Two Scikit-learn pipelines:
1. Linear Regression predicts delivery time in minutes.
2. TF-IDF + LinearSVC classifies customer reviews as positive, negative, or neutral.

## Requirements
Python 3.10+ recommended.

## Setup and run (Windows PowerShell)
```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python main.py
```

## Setup and run (macOS/Linux)
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py
```

The first run generates 35,000 synthetic delivery records and 35,000 synthetic
review records under `data/`. Existing CSV files are not overwritten.
All paths are anchored to the project location, so run from another working
directory if needed using the full path to `main.py`.

## CSV schemas

`data/deliveries.csv`: `distance_km`, `preparation_time_min`,
`partner_experience_years`, `traffic_level`, `weather`, `delivery_time_min`.

`data/reviews.csv`: `review_text`, `sentiment` (`positive`, `negative`, `neutral`).

## Tests
```bash
python -m unittest discover -s tests -v
```
Tests run automatically on GitHub push and pull request using GitHub Actions.

## Output
`reports/performance.json` contains record counts, evaluation metrics,
and measured training/prediction times. Timings depend on your CPU, Python,
library versions, and system load; do not compare them as universal benchmarks.

## Design notes and trade-offs
- Regression uses a preprocessing + LinearRegression pipeline. One-hot encoding
  handles categorical inputs and ignores unseen categories at prediction time.
- Sentiment uses TF-IDF bigrams + LinearSVC. LinearSVC is an SVM variant that
  scales better than kernel SVC on this text dataset.
- Pipelines ensure text vocabulary and numeric/category preprocessing are
  learned from training data only, reducing train/test leakage.
- Synthetic data validates the software workflow, not real-world predictive
  quality. Replace it with representative, consented operational data before
  making business decisions.
- Synthetic review templates are repetitive; high evaluation scores would not
  establish real customer-sentiment performance.
- Models are trained at runtime and not persisted. Add versioned model storage
  and monitoring before production deployment.

## Input validation and security
The code checks required columns, empty datasets, missing values, invalid
numeric values, and blank review text. Do not commit real customer data,
credentials, or private delivery information. Keep `.env` and generated data
out of Git. Review dependency updates before deployment.

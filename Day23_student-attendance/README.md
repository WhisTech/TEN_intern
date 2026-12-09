# Day 23 — Student Attendance Portal
## Scikit-Learn Regression + Text Sentiment Classification

This project combines both Day 23 tasks and processes **55,000 synthetic student records**.

**Domain note:** The task template mentions housing-price prediction, but this is a Student Attendance Portal. To keep the project domain consistent, Linear Regression predicts **student attendance percentage**. It demonstrates the same regression workflow (train/test split, prediction, MSE, RMSE and R²). The second task classifies student feedback as Positive, Neutral or Negative.

## Features
### Task 1 — Regression
- Generates 55,000 synthetic records.
- Trains Scikit-Learn `LinearRegression`.
- Predicts attendance percentage from numeric student/course features.
- Uses an 80:20 train/test split.
- Reports MSE, RMSE, MAE and R².
### Task 2 — Sentiment classification
- Generates synthetic student feedback text.
- Converts text to numeric features with TF-IDF.
- Trains a `DecisionTreeClassifier`.
- Reports accuracy, precision, recall, F1-score and confusion matrix.

## Structure
```text
student-attendance-portal-day23/
├── config/settings.py
├── data/
├── notebooks/day23_models.ipynb
├── reports/
├── src/data_generator.py
├── src/models.py
├── tests/test_day23.py
├── main.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Setup
You already created your Conda environment. Activate it (replace the name if needed):
```powershell
conda activate attendance-day21
python -m pip install -r requirements.txt
```

## One-command run
```powershell
python main.py
```
This generates 55,000 records, trains both models, evaluates them, and saves metrics, predictions and trained models.

## Tests
```powershell
python -m pytest -v
```
Tests use a small dataset for fast execution. They cover generation, invalid inputs, regression output and sentiment predictions.

## Outputs
| File | Description |
|---|---|
| `data/student_records.csv` | Synthetic dataset |
| `reports/regression_metrics.json` | MSE, RMSE, MAE and R² |
| `reports/sentiment_metrics.json` | Classification metrics and confusion matrix |
| `reports/benchmark.json` | Actual runtime and peak traced memory |
| `reports/regression_predictions.csv` | Actual and predicted attendance |
| `reports/sentiment_predictions.csv` | Actual and predicted sentiment |
| `reports/regression_model.joblib` | Trained regression model |
| `reports/sentiment_pipeline.joblib` | TF-IDF + Decision Tree pipeline |

## Dataset columns
`student_id`, `department`, `year`, `total_classes`, `late_count`, `commute_minutes`, `prior_gpa`, `study_hours`, `participation_score`, `attendance_percentage`, `feedback_text`, `sentiment`.

## Model design
- Regression features: total classes, late count, commute time, prior GPA, study hours and participation score.
- Regression target: attendance percentage. The target is not used as an input feature.
- Sentiment: TF-IDF vectorization followed by a Decision Tree classifier.
- Both models use reproducible splits. Sentiment uses stratification to preserve class proportions.

## Input validation and error handling
Rejects empty data, missing columns, duplicate/missing IDs, invalid numeric values, out-of-range attendance, empty feedback and unsupported sentiment labels.

## Security
Uses synthetic data only; no credentials, personal student information or external services. Do not commit real student records or private feedback to a public repository.

## Performance
Actual elapsed time and Python-tracked peak memory are saved to `reports/benchmark.json`. Results depend on your computer; measure locally rather than copying another machine's timing.

## Trade-offs
- Linear Regression is fast and interpretable but may underfit non-linear patterns.
- MSE penalizes large errors; RMSE is in attendance percentage points.
- A depth-limited Decision Tree is explainable but may still overfit.
- TF-IDF does not deeply understand context, sarcasm or mixed-language text.
- Synthetic templated feedback is for demonstrating the workflow, not proving real-world sentiment accuracy.
- This project trains and evaluates models locally; it does not deploy an API.

## References
- Linear Regression: https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LinearRegression.html
- Train/test split: https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.train_test_split.html
- TF-IDF: https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html
- Decision Tree: https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeClassifier.html
- Avoiding leakage: https://scikit-learn.org/stable/common_pitfalls.html

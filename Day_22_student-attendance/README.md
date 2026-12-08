# Day 22 — Student Attendance Portal
## Pandas Data Pre-processing + Exploratory Data Visualizations

A beginner-friendly project that creates **50,000 synthetic student-course records**, cleans the tabular data, handles outliers, encodes categorical columns, creates a reproducible train/test split, and saves exploratory charts.

> This project uses synthetic data only. It does not contain real student information.

## 1. What this project does

### Task 1 — Pandas data pre-processing
- Generates 50,000 attendance-related records.
- Checks required columns, empty data, missing values, and invalid values.
- Handles missing numeric values using training-set medians.
- Handles missing categorical values using the training-set most frequent value.
- Detects and caps numeric outliers using the IQR method.
- Encodes categorical features using one-hot encoding.
- Splits data into training and testing sets (80:20).
- Saves cleaned train/test CSV files and preprocessing details.

### Task 2 — Exploratory data visualizations
Saves these charts in `reports/charts/`:
1. `attendance_distribution.png` — distribution curve/histogram.
2. `numeric_correlation.png` — numeric feature correlation heatmap.
3. `attendance_by_department.png` — average attendance by department.
4. `feature_heatmap.png` — compact heatmap of selected numeric features.

## 2. Project structure

```text
student-attendance-portal-day22/
├── config/
│   ├── __init__.py
│   └── settings.py
├── data/
├── notebooks/
│   └── attendance_eda.ipynb
├── reports/
│   └── charts/
├── src/
│   ├── __init__.py
│   ├── data_generator.py
│   ├── preprocessing.py
│   └── visualizations.py
├── tests/
│   ├── __init__.py
│   └── test_project.py
├── main.py
├── requirements.txt
├── .gitignore
└── README.md
```

## 3. Environment setup

You said your Conda environment is already created. Activate it (replace the name if yours differs):

```powershell
conda activate attendance-day21
```

Install packages:

```powershell
python -m pip install -r requirements.txt
```

## 4. One-command execution

Run from the project root:

```powershell
python main.py
```

This creates the 50,000-row dataset, validates it, preprocesses it, creates charts, and writes the benchmark report.

## 5. Run tests

```powershell
python -m pytest -v
```

The tests are intentionally small and straightforward. They check the main workflow and common invalid inputs; they do not run the full 50,000-row benchmark.

## 6. Output files

After running `python main.py`:

| Output | Description |
|---|---|
| `data/attendance_raw.csv` | Generated raw dataset |
| `data/train_processed.csv` | Processed training features and target |
| `data/test_processed.csv` | Processed testing features and target |
| `reports/preprocessing_summary.json` | Missing-value and outlier summary |
| `reports/benchmark.json` | Actual runtime and peak memory measurement |
| `reports/charts/*.png` | Saved exploratory charts |

## 7. Dataset columns

| Column | Meaning |
|---|---|
| `student_id` | Synthetic student identifier |
| `department` | Student department |
| `year` | Academic year |
| `course_type` | Course category |
| `total_classes` | Number of scheduled classes |
| `late_count` | Number of late arrivals |
| `commute_minutes` | Simulated commute duration |
| `prior_gpa` | Simulated previous GPA |
| `attendance_percentage` | Attendance percentage, used for EDA |
| `at_risk` | Target: 1 if attendance is below 75%, otherwise 0 |

`attendance_percentage` is deliberately excluded from model features because it directly defines the target and would cause target leakage.

## 8. Preprocessing design

1. Generate and validate the raw data.
2. Split into train and test sets using a fixed random seed.
3. Calculate imputation values and IQR outlier limits from the training set only.
4. Apply those same learned values and limits to train and test data.
5. One-hot encode categories and align test columns to training columns.
6. Save the processed datasets.

This ordering prevents information from the test set influencing preprocessing. A fixed `random_state` makes the split reproducible.

## 9. Performance measurement

The program records actual elapsed time and Python-tracked peak memory in `reports/benchmark.json`. Results depend on your computer, installed libraries, and disk speed. Do not copy another machine's timing as your own.

## 10. Input validation and error handling

- Rejects empty datasets and missing required columns.
- Rejects invalid attendance percentages and negative count/duration values.
- Handles blank values in supported feature columns through train-fitted imputation.
- Reports clear exceptions rather than silently continuing with invalid input.

## 11. Security checks

- Uses synthetic records only.
- Does not request passwords, API keys, or personal student details.
- Does not connect to external services or upload datasets.
- Do not commit real student data or generated private datasets to a public repository.

## 12. Trade-offs

- IQR capping reduces the influence of extreme values but may also compress legitimate unusual observations.
- Median/mode imputation is simple and robust for a learning project, but does not model complex missing-data patterns.
- One-hot encoding is easy to inspect; it can increase the number of columns when categories are numerous.
- The dataset is synthetic, so charts and model-ready data demonstrate the workflow rather than real institutional trends.
- The project creates prepared datasets but does not train or deploy a predictive model.

## 13. Reference documentation

- Pandas categorical data: https://pandas.pydata.org/docs/user_guide/categorical.html
- Scikit-learn train/test split: https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.train_test_split.html
- Scikit-learn preprocessing and leakage guidance: https://scikit-learn.org/stable/common_pitfalls.html

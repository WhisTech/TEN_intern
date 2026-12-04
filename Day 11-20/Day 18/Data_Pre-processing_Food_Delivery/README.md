# Food Delivery Data Pre-processing

## Project Overview

This project focuses on cleaning and preprocessing a Food Delivery dataset using Python and Pandas. It prepares raw delivery data for machine learning by handling missing values, removing duplicate records, managing outliers, encoding categorical variables, and scaling numerical features.

## Objectives

- Generate a food delivery dataset.
- Handle missing values.
- Remove duplicate records.
- Detect and clip numerical outliers using the IQR method.
- Encode categorical features using One-Hot Encoding.
- Scale numerical features using StandardScaler.
- Split data into training and testing sets.
- Save the preprocessing pipeline and processed datasets.
- Generate a preprocessing report.
- Validate preprocessing functionality using automated tests.

## Project Structure

```text
Data_Pre-processing_Food_Delivery/
│
├── .github/
│   └── workflows/
│       └── ci.yml
│
├── data/
│   └── food_delivery.csv
│
├── output/
│   ├── X_train.npz
│   ├── X_test.npz
│   ├── y_train.csv
│   ├── y_test.csv
│   ├── preprocessor.joblib
│   ├── feature_names.csv
│   └── report.json
│
├── tests/
│   └── test_preprocess.py
│
├── generate_data.py
├── main.py
├── config.json
├── requirements.txt
├── .gitignore
└── README.md
```

## Technologies Used

- Python 3.11
- Pandas
- NumPy
- Scikit-learn
- SciPy
- Joblib
- Pytest
- GitHub Actions

## Installation

Clone the repository:

```bash
git clone <your-repository-url>
```

Navigate to the project directory:

```bash
cd Data_Pre-processing_Food_Delivery
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Execution

### Step 1: Generate the dataset

```bash
python generate_data.py
```

### Step 2: Run preprocessing

```bash
python main.py
```

### Step 3: Run automated tests

```bash
python -m pytest tests/ -v
```

## Data Pre-processing Pipeline

1. Load and validate the dataset.
2. Remove duplicate records.
3. Validate the target variable.
4. Separate input features and target.
5. Impute missing numerical values using the median.
6. Impute missing categorical values.
7. Clip numerical outliers using the IQR method.
8. Scale numerical features.
9. Encode categorical features using One-Hot Encoding.
10. Split the dataset into training and testing sets.

The preprocessing pipeline is fitted only on the training data to prevent data leakage.

## Output Files

| File | Description |
|---|---|
| X_train.npz | Processed training features |
| X_test.npz | Processed testing features |
| y_train.csv | Training target values |
| y_test.csv | Testing target values |
| preprocessor.joblib | Saved preprocessing pipeline |
| feature_names.csv | Processed feature names |
| report.json | Preprocessing summary and metrics |

## Automated Testing

The project includes six automated tests covering:

- IQR outlier clipping
- Feature name extraction
- Missing value handling
- Unknown category handling
- Duplicate removal
- Missing target validation

GitHub Actions can automatically execute these tests on pushes and pull requests.

## Conclusion

This project demonstrates a structured data preprocessing workflow for a food delivery dataset. It transforms raw data into machine-learning-ready features while maintaining a reusable preprocessing pipeline and automated validation.

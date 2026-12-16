# Design Notes — Task 1: Job Board Platform Data Pre-processing

## 1. Architecture & Data Flow
1. **External Configuration (`config/settings.yaml`)**: Decouples schema rules, IQR multipliers, feature lists, random seeds, and split ratios from Python code. Supports `JOBBOARD_NUM_RECORDS` environment override.
2. **Input Gate (`src/validators.py`)**: Fails fast before heavy computation if required columns are missing, missingness exceeds `max_missing_ratio`, target labels are non-binary, or numeric values violate domain bounds.
3. **Deterministic Cleaning (`src/preprocessor.py`)**:
   - Deduplicates by `job_id` (`keep="first"`).
   - Repairs inverted salary ranges (`salary_max_usd < salary_min_usd`).
   - Clips extreme outliers via IQR fences (`[Q1 - 1.5*IQR, Q3 + 1.5*IQR]`) rather than dropping rows, preserving volume across minority job categories.
   - Engineers domain features (`salary_spread_usd`, `salary_midpoint_usd`, `applicants_per_day`).
4. **Leakage-Safe Splitting & Encoding**:
   - Performs stratified `70% / 15% / 15%` train/validation/test split **before** fitting `SimpleImputer`, `StandardScaler`, `OrdinalEncoder`, and `OneHotEncoder`.
   - `handle_unknown="ignore"` on `OneHotEncoder` and `unknown_value=-1` on `OrdinalEncoder` ensure production resilience when unseen categories appear at inference time.

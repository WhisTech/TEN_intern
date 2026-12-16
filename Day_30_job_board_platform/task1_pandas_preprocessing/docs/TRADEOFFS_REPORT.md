# Engineering Trade-Offs Report — Task 1 (90,000 Records)

| Decision Area | Chosen Approach | Alternative Considered | Why Chosen & Trade-Off |
| :--- | :--- | :--- | :--- |
| **Outlier Handling** | IQR Winsorization (Clipping at `1.5 * IQR`) | Row deletion or Z-score filtering | Job salaries and applicant counts are right-skewed. Clipping preserves all 90k training rows and prevents data loss in rare `Executive` roles, at the cost of capping true ultra-high compensation tails. |
| **Categorical Encoding** | Hybrid: `OrdinalEncoder` for ordered rank (`experience_level`, `company_size`) + `OneHotEncoder` for nominal features | Pure One-Hot or Target Encoding | Preserves monotonic seniority order without expanding dimensionality, while avoiding target-encoding leakage on nominal fields (`role_category`, `remote_policy`). |
| **Tabular Engine** | Vectorized `pandas` + `scikit-learn` `ColumnTransformer` | Polars / PySpark | At 90,000 rows (~12 MB CSV), pandas + scikit-learn completes end-to-end in under 1 second with zero serialization overhead into NumPy arrays. Beyond ~5M rows, Polars or DuckDB would become preferable. |
| **Artifact Storage** | Compressed NumPy archive (`.npz`) + cleaned CSV | Raw uncompressed `.npy` or Pickle | `.npz` reduces disk footprint by ~75% without unsafe `pickle` deserialization risks (`allow_pickle=False` compatible for numeric arrays). |

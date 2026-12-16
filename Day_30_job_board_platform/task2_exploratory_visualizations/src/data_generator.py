import numpy as np
import pandas as pd


def generate_job_board_dataset(num_records: int = 90000, seed: int = 42) -> pd.DataFrame:
    """Generate realistic synthetic Job Board tabular records with realistic noise & outliers."""
    if num_records <= 0:
        raise ValueError("num_records must be positive")

    rng = np.random.default_rng(seed)

    roles = np.array(["Backend Engineer", "Data Scientist", "Product Manager", "DevOps", "Frontend Engineer", "UX Designer"])
    role_probs = [0.26, 0.18, 0.14, 0.15, 0.17, 0.10]
    role_cat = rng.choice(roles, size=num_records, p=role_probs)

    exp_levels = np.array(["Entry", "Mid", "Senior", "Lead", "Executive"])
    exp_probs = [0.22, 0.34, 0.28, 0.11, 0.05]
    exp_col = rng.choice(exp_levels, size=num_records, p=exp_probs)

    emp_types = rng.choice(["Full-time", "Contract", "Part-time"], size=num_records, p=[0.82, 0.13, 0.05])
    remote_pol = rng.choice(["Remote", "Hybrid", "Onsite"], size=num_records, p=[0.42, 0.38, 0.20])
    loc_tier = rng.choice(["Tier-1 Metro", "Tier-2 City", "Emerging Hub"], size=num_records, p=[0.48, 0.35, 0.17])
    comp_size = rng.choice(["1-50", "51-200", "201-1000", "1001-5000", "5000+"], size=num_records, p=[0.20, 0.24, 0.25, 0.16, 0.15])

    exp_base_salary = {
        "Entry": 68000,
        "Mid": 102000,
        "Senior": 142000,
        "Lead": 175000,
        "Executive": 225000,
    }
    tier_mult = {"Tier-1 Metro": 1.18, "Tier-2 City": 1.0, "Emerging Hub": 0.86}

    base = np.array([exp_base_salary[e] for e in exp_col], dtype=np.float64)
    mult = np.array([tier_mult[t] for t in loc_tier], dtype=np.float64)
    noise = rng.normal(0, 12000, size=num_records)

    salary_min = np.clip(base * mult + noise, 28000, 420000).round(2)
    spread = rng.uniform(10000, 45000, size=num_records).round(2)
    salary_max = (salary_min + spread).round(2)

    exp_years_map = {"Entry": 1, "Mid": 4, "Senior": 7, "Lead": 10, "Executive": 14}
    years_exp = np.clip(
        np.array([exp_years_map[e] for e in exp_col]) + rng.integers(-1, 3, size=num_records),
        0,
        30,
    ).astype(np.float64)

    skills_count = rng.integers(3, 18, size=num_records).astype(np.float64)
    days_open = rng.integers(2, 95, size=num_records).astype(np.float64)

    remote_boost = np.where(remote_pol == "Remote", 1.45, np.where(remote_pol == "Hybrid", 1.1, 0.85))
    applicant_count = np.maximum(
        1,
        (rng.poisson(lam=35, size=num_records) * remote_boost * (days_open / 25.0)).astype(int),
    ).astype(np.float64)

    # Target: hired_flag influenced by salary competitiveness, skills, and applicant volume
    logit = (
        -0.4
        + 0.000006 * (salary_min - 110000)
        + 0.04 * (skills_count - 8)
        + 0.004 * np.minimum(applicant_count, 200)
        - 0.012 * days_open
        + np.where(remote_pol == "Remote", 0.25, 0.0)
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    hired_flag = (rng.uniform(0, 1, size=num_records) < prob).astype(int)

    df = pd.DataFrame(
        {
            "job_id": [f"JOB-{i:06d}" for i in range(1, num_records + 1)],
            "role_category": role_cat,
            "experience_level": exp_col,
            "employment_type": emp_types,
            "remote_policy": remote_pol,
            "location_tier": loc_tier,
            "company_size": comp_size,
            "salary_min_usd": salary_min,
            "salary_max_usd": salary_max,
            "years_experience_req": years_exp,
            "skills_count": skills_count,
            "applicant_count": applicant_count,
            "days_open": days_open,
            "hired_flag": hired_flag,
        }
    )

    # Inject controlled missing values (~1.5%) and extreme outliers (~0.5%) to exercise cleaning
    if num_records >= 20:
        miss_idx_sal = rng.choice(num_records, size=max(1, int(num_records * 0.015)), replace=False)
        miss_idx_cat = rng.choice(num_records, size=max(1, int(num_records * 0.01)), replace=False)
        outlier_idx = rng.choice(num_records, size=max(1, int(num_records * 0.005)), replace=False)
        dup_idx = rng.choice(num_records, size=max(1, int(num_records * 0.002)), replace=False)

        df.loc[miss_idx_sal, "salary_min_usd"] = np.nan
        df.loc[miss_idx_cat, "company_size"] = np.nan
        df.loc[outlier_idx, "salary_max_usd"] = 850000.0
        df.loc[outlier_idx, "applicant_count"] = 18500.0
        df = pd.concat([df, df.iloc[dup_idx]], ignore_index=True)

    return df

from pathlib import Path
from typing import Any, Dict, List
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def prepare_eda_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    eda = df.drop_duplicates(subset=["job_id"]).copy()
    for col in ["salary_min_usd", "salary_max_usd", "years_experience_req", "skills_count", "applicant_count", "days_open"]:
        eda[col] = pd.to_numeric(eda[col], errors="coerce")
    eda["salary_min_usd"] = eda["salary_min_usd"].fillna(eda["salary_min_usd"].median())
    eda["salary_max_usd"] = eda["salary_max_usd"].fillna(eda["salary_min_usd"] + 15000.0)
    eda["salary_max_usd"] = np.clip(eda["salary_max_usd"], eda["salary_min_usd"], 450000.0)
    eda["applicant_count"] = np.clip(eda["applicant_count"].fillna(0), 0, 1000.0)
    eda["salary_midpoint_usd"] = (eda["salary_min_usd"] + eda["salary_max_usd"]) / 2.0
    return eda


def generate_all_charts(df: pd.DataFrame, charts_dir: Path, cfg: Dict[str, Any]) -> List[str]:
    charts_dir.mkdir(parents=True, exist_ok=True)
    viz_cfg = cfg["visualization"]
    dpi = int(viz_cfg["dpi"])
    sns.set_theme(style=viz_cfg["style"])

    eda_df = prepare_eda_dataframe(df)
    saved_files: List[str] = []

    # 1. Visual Correlation Matrix (Pearson + Spearman side-by-side)
    num_cols = [c for c in viz_cfg["numeric_columns"] if c in eda_df.columns]
    pearson_corr = eda_df[num_cols].corr(method="pearson")
    spearman_corr = eda_df[num_cols].corr(method="spearman")

    fig, axes = plt.subplots(1, 2, figsize=(16, 6.5))
    mask = np.triu(np.ones_like(pearson_corr, dtype=bool), k=1)
    sns.heatmap(
        pearson_corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
        vmin=-1, vmax=1, center=0, ax=axes[0], cbar_kws={"shrink": 0.8}
    )
    axes[0].set_title(f"Pearson Linear Correlation (n={len(eda_df):,})", fontsize=12, fontweight="bold")

    sns.heatmap(
        spearman_corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
        vmin=-1, vmax=1, center=0, ax=axes[1], cbar_kws={"shrink": 0.8}
    )
    axes[1].set_title(f"Spearman Rank Correlation (n={len(eda_df):,})", fontsize=12, fontweight="bold")
    fig.tight_layout()
    p1 = charts_dir / "01_correlation_matrices.png"
    fig.savefig(p1, dpi=dpi)
    plt.close(fig)
    saved_files.append(p1.name)

    # 2. Feature Heatmaps: Role x Experience Median Salary & Hire Conversion Rate
    exp_order = ["Entry", "Mid", "Senior", "Lead", "Executive"]
    existing_exp = [e for e in exp_order if e in eda_df["experience_level"].unique()]

    sal_pivot = (
        eda_df.pivot_table(
            index="role_category", columns="experience_level", values="salary_midpoint_usd", aggfunc="median"
        )
        .reindex(columns=existing_exp)
        / 1000.0
    )
    hire_pivot = (
        eda_df.pivot_table(
            index="role_category", columns="experience_level", values="hired_flag", aggfunc="mean"
        )
        .reindex(columns=existing_exp)
        * 100.0
    )

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    sns.heatmap(sal_pivot, annot=True, fmt=".1f", cmap="YlGnBu", ax=axes[0])
    axes[0].set_title("Median Salary Midpoint ($K) by Role & Seniority", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Experience Level")
    axes[0].set_ylabel("Role Category")

    sns.heatmap(hire_pivot, annot=True, fmt=".1f", cmap="magma_r", ax=axes[1])
    axes[1].set_title("Hire Conversion Rate (%) by Role & Seniority", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Experience Level")
    axes[1].set_ylabel("")
    fig.tight_layout()
    p2 = charts_dir / "02_feature_heatmaps_role_experience.png"
    fig.savefig(p2, dpi=dpi)
    plt.close(fig)
    saved_files.append(p2.name)

    # 3. Distribution Curves: Salary Midpoint KDE by Experience & Remote Policy
    cap = int(viz_cfg.get("kde_sample_cap", 30000))
    plot_df = eda_df.sample(n=min(len(eda_df), cap), random_state=int(cfg["project"]["random_seed"]))

    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    sns.histplot(
        data=plot_df, x="salary_midpoint_usd", hue="experience_level",
        hue_order=existing_exp, kde=True, element="step", stat="density", common_norm=False, ax=axes[0, 0]
    )
    axes[0, 0].set_title("Salary Midpoint Distribution & KDE by Seniority", fontweight="bold")
    axes[0, 0].set_xlabel("Salary Midpoint (USD)")

    sns.kdeplot(
        data=plot_df, x="applicant_count", hue="remote_policy",
        fill=True, common_norm=False, alpha=0.35, ax=axes[0, 1]
    )
    axes[0, 1].set_title("Applicant Volume KDE Curves by Remote Policy", fontweight="bold")
    axes[0, 1].set_xlabel("Applicants per Posting")

    sns.violinplot(
        data=plot_df, x="remote_policy", y="salary_midpoint_usd",
        inner="quartile", ax=axes[1, 0]
    )
    axes[1, 0].set_title("Salary Midpoint Quartiles by Remote Policy", fontweight="bold")
    axes[1, 0].set_xlabel("Remote Policy")
    axes[1, 0].set_ylabel("Salary Midpoint (USD)")

    sns.histplot(
        data=plot_df, x="days_open", hue="hired_flag",
        kde=True, bins=30, stat="density", common_norm=False, ax=axes[1, 1]
    )
    axes[1, 1].set_title("Posting Duration (Days Open) Distribution by Hire Outcome", fontweight="bold")
    axes[1, 1].set_xlabel("Days Open")

    fig.tight_layout()
    p3 = charts_dir / "03_distribution_curves_multi_panel.png"
    fig.savefig(p3, dpi=dpi)
    plt.close(fig)
    saved_files.append(p3.name)

    # 4. Binned Joint Relationship Heatmap (2D Density + Trend) for 90k Scale
    fig, ax = plt.subplots(figsize=(9, 6.5))
    hb = ax.hexbin(
        eda_df["years_experience_req"],
        eda_df["salary_midpoint_usd"] / 1000.0,
        gridsize=28,
        cmap="viridis",
        mincnt=1,
    )
    cb = fig.colorbar(hb, ax=ax)
    cb.set_label("Job Posting Count")
    ax.set_title(f"Experience Required vs. Salary Midpoint Density (n={len(eda_df):,})", fontweight="bold")
    ax.set_xlabel("Years of Experience Required")
    ax.set_ylabel("Salary Midpoint ($K USD)")
    fig.tight_layout()
    p4 = charts_dir / "04_experience_salary_hexbin_density.png"
    fig.savefig(p4, dpi=dpi)
    plt.close(fig)
    saved_files.append(p4.name)

    return saved_files

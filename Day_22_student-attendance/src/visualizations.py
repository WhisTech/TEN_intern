
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

def create_visualizations(df, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # Distribution curve + histogram
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(df["attendance_percentage"], bins=30, kde=True, ax=ax)
    ax.set_title("Attendance Percentage Distribution")
    ax.set_xlabel("Attendance percentage")
    fig.tight_layout()
    fig.savefig(output_dir / "attendance_distribution.png", dpi=130)
    plt.close(fig)

    # Numeric correlation heatmap
    numeric = df[[
        "total_classes", "late_count", "commute_minutes",
        "prior_gpa", "attendance_percentage", "at_risk"
    ]].corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(numeric, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Numeric Feature Correlation")
    fig.tight_layout()
    fig.savefig(output_dir / "numeric_correlation.png", dpi=130)
    plt.close(fig)

    # Department comparison
    department_avg = df.groupby("department", dropna=False)["attendance_percentage"].mean().sort_values()
    fig, ax = plt.subplots(figsize=(9, 5))
    department_avg.plot(kind="barh", ax=ax)
    ax.set_title("Average Attendance by Department")
    ax.set_xlabel("Average attendance (%)")
    fig.tight_layout()
    fig.savefig(output_dir / "attendance_by_department.png", dpi=130)
    plt.close(fig)

    # Compact selected-feature heatmap (sample rows to keep chart readable)
    sample = df[["total_classes", "late_count", "commute_minutes",
                 "prior_gpa", "attendance_percentage"]].head(30)
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.heatmap(sample.T, cmap="YlGnBu", ax=ax)
    ax.set_title("Selected Feature Heatmap (First 30 Records)")
    ax.set_xlabel("Record index")
    fig.tight_layout()
    fig.savefig(output_dir / "feature_heatmap.png", dpi=130)
    plt.close(fig)

    return [
        "attendance_distribution.png",
        "numeric_correlation.png",
        "attendance_by_department.png",
        "feature_heatmap.png",
    ]

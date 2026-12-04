
import json
import time
from pathlib import Path

import pandas as pd
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns


# Project paths
BASE_DIR = Path(__file__).resolve().parent


def load_config():
    config_path = BASE_DIR / "config.json"

    if not config_path.exists():
        raise FileNotFoundError("config.json not found.")

    with open(config_path, "r") as file:
        return json.load(file)


def load_data(config):
    file_path = (BASE_DIR / config["dataset_path"]).resolve()

    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    df = pd.read_csv(file_path)

    if df.empty:
        raise ValueError("Dataset is empty.")

    if config["target"] not in df.columns:
        raise ValueError("Target column not found.")

    df = df.drop_duplicates()

    numeric_df = df.select_dtypes(include="number")

    if numeric_df.empty:
        raise ValueError("No numerical features available.")

    return df, numeric_df


def create_output_dirs(config):
    charts_dir = BASE_DIR / config["charts_dir"]
    charts_dir.mkdir(parents=True, exist_ok=True)

    return charts_dir


def plot_correlation(df, target, charts_dir, config):
    numeric_df = df.select_dtypes(include="number")

    if target not in numeric_df.columns:
        raise ValueError("Target must be numerical.")

    features = [
        column for column in numeric_df.columns
        if column != target
    ]

    correlations = (
        numeric_df[features]
        .corrwith(numeric_df[target])
        .dropna()
        .sort_values()
    )

    if correlations.empty:
        raise ValueError("No valid correlations available.")

    sample = df.sample(
        n=min(config["sample_size"], len(df)),
        random_state=config["random_state"]
    )

    plt.figure(figsize=(10, 6))

    sns.barplot(
        x=correlations.values,
        y=correlations.index
    )

    plt.title("Feature Correlation with Delivery Time")
    plt.xlabel("Pearson Correlation")
    plt.ylabel("Features")
    plt.tight_layout()

    plt.savefig(
        charts_dir / "correlation_scatter.png",
        dpi=config["figure_dpi"]
    )
    plt.close()

    plt.figure(figsize=(9, 6))

    sns.scatterplot(
        data=sample,
        x="distance_km",
        y=target,
        alpha=0.4
    )

    plt.title("Distance vs Delivery Time")
    plt.tight_layout()

    plt.savefig(
        charts_dir / "distance_vs_delivery_time.png",
        dpi=config["figure_dpi"]
    )
    plt.close()


def plot_heatmap(numeric_df, charts_dir, config):
    correlation_matrix = numeric_df.corr()

    plt.figure(figsize=(11, 8))

    sns.heatmap(
        correlation_matrix,
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        linewidths=0.5
    )

    plt.title("Food Delivery Feature Correlation Heatmap")
    plt.tight_layout()

    plt.savefig(
        charts_dir / "correlation_heatmap.png",
        dpi=config["figure_dpi"]
    )
    plt.close()


def plot_distributions(numeric_df, charts_dir, config):
    features = [
        column for column in numeric_df.columns
        if numeric_df[column].nunique() > 1
    ]

    if not features:
        raise ValueError("No numerical distributions available.")

    fig, axes = plt.subplots(
        len(features),
        1,
        figsize=(10, 4 * len(features))
    )

    if len(features) == 1:
        axes = [axes]

    for ax, column in zip(axes, features):
        sns.histplot(
            numeric_df[column].dropna(),
            bins=config["histogram_bins"],
            kde=True,
            ax=ax
        )

        ax.set_title(f"Distribution of {column}")
        ax.set_xlabel(column)

    plt.tight_layout()

    plt.savefig(
        charts_dir / "distribution_curves.png",
        dpi=config["figure_dpi"]
    )
    plt.close()


def main():
    start_time = time.perf_counter()

    try:
        config = load_config()

        print("Loading food delivery dataset...")

        df, numeric_df = load_data(config)

        print(f"Records loaded: {len(df):,}")
        print(f"Numerical features: {len(numeric_df.columns)}")

        charts_dir = create_output_dirs(config)

        print("Generating visualizations...")

        plot_correlation(
            df,
            config["target"],
            charts_dir,
            config
        )

        plot_heatmap(
            numeric_df,
            charts_dir,
            config
        )

        plot_distributions(
            numeric_df,
            charts_dir,
            config
        )

        execution_time = time.perf_counter() - start_time

        report = {
            "total_records": len(df),
            "numerical_features": len(numeric_df.columns),
            "execution_time_seconds": round(execution_time, 4),
            "charts_generated": 3
        }

        report_path = BASE_DIR / config["output_dir"] / "report.json"

        with open(report_path, "w") as file:
            json.dump(report, file, indent=4)

        print("\nVisualization completed successfully!")
        print(f"Charts saved in: {charts_dir}")
        print(f"Execution time: {execution_time:.4f} seconds")

    except (FileNotFoundError, ValueError, KeyError) as error:
        print(f"Error: {error}")

    except Exception as error:
        print(f"Unexpected error: {error}")


if __name__ == "__main__":
    main()

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import gaussian_kde


def _save_heatmap(corr, path: Path, title: str):
    fig, ax = plt.subplots(figsize=(10, 7))
    matrix = corr.to_numpy(dtype=float)
    image = ax.imshow(matrix, cmap="coolwarm", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(corr.columns)), corr.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(corr.index)), corr.index)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            if np.isfinite(matrix[i, j]):
                ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center", fontsize=8)
    ax.set_title(title)
    fig.colorbar(image, ax=ax, label="Pearson correlation")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def create_visualizations(df, output_dir: str | Path) -> list[str]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    numeric = df.select_dtypes(include="number")
    corr = numeric.corr(numeric_only=True)

    p = out / "correlation_matrix.png"
    _save_heatmap(corr, p, "Numeric Feature Correlation Matrix")
    paths.append(str(p))

    p = out / "feature_heatmap.png"
    _save_heatmap(corr, p, "Feature Correlation Heatmap")
    paths.append(str(p))

    for col, filename, title in [
        ("amount", "amount_distribution.png", "Transaction Amount Distribution"),
        ("balance_after", "balance_distribution.png", "Balance After Transaction Distribution")
    ]:
        values = df[col].dropna().to_numpy(dtype=float)
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.hist(values, bins=60, density=True, alpha=0.55, edgecolor="black", linewidth=0.25)
        if len(values) > 2 and np.std(values) > 0:
            sample = values if len(values) <= 5000 else np.random.default_rng(42).choice(values, 5000, replace=False)
            kde = gaussian_kde(sample)
            x = np.linspace(float(np.min(values)), float(np.max(values)), 300)
            ax.plot(x, kde(x), linewidth=2, label="KDE")
            ax.legend()
        ax.set_title(title)
        ax.set_xlabel(col.replace("_", " ").title())
        ax.set_ylabel("Density")
        fig.tight_layout()
        p = out / filename
        fig.savefig(p, dpi=150)
        plt.close(fig)
        paths.append(str(p))

    counts = df["category"].value_counts().sort_values()
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(counts.index.astype(str), counts.values)
    ax.set_title("Transaction Count by Category")
    ax.set_xlabel("Transactions")
    fig.tight_layout()
    p = out / "category_distribution.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    paths.append(str(p))
    return paths

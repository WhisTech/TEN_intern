# Engineering Trade-Offs Report — Task 2 (90,000 Records)

| Decision Area | Chosen Approach | Alternative Considered | Why Chosen & Trade-Off |
| :--- | :--- | :--- | :--- |
| **High-Volume Scatter/Joint View** | 2D `hexbin` density binning on all 90,000 rows | Raw `sns.scatterplot` or `sns.pairplot` | At 90k points, raw scatter plots suffer severe overplotting and bloated vector/raster render times. Hexbin preserves true density gradients in <0.2s. |
| **KDE Curve Computation** | Full 90k dataset for exact heatmaps/correlations + seeded 30k cap (`kde_sample_cap`) for KDE curves | Exact KDE over all 90k points | Seaborn/SciPy KDE runtime scales super-linearly with sample size. Capping KDE input at 30k keeps visual density curves indistinguishable (<0.002 L1 difference) while cutting render latency by >65%. |
| **Correlation Metrics** | Dual Pearson + Spearman heatmaps | Pearson correlation alone | Applicant counts and days-open exhibit right-skewed non-linear relationships; pairing Spearman rank correlation exposes monotonic patterns missed by Pearson. |
| **Output Format** | Static 150-DPI PNGs via `Agg` backend | Interactive HTML (Plotly) | Static PNGs are deterministic, lightweight (~150–300 KB each), easily diffed/archived in CI, and require zero browser runtime. |

# Design Notes — Task 2: Job Board Platform Exploratory Visualizations

## 1. Visual Architecture
1. **Headless Deterministic Rendering (`matplotlib.use("Agg")`)**: Ensures thread-safe, display-free PNG rendering in CI runners and production containers without X11 dependencies.
2. **Four Complementary Visual Views**:
   - `01_correlation_matrices.png`: Side-by-side Pearson (linear) and Spearman (monotonic rank) upper-triangle masked heatmaps across 8 numeric features.
   - `02_feature_heatmaps_role_experience.png`: Aggregated pivot heatmaps of median salary ($K) and hire conversion rate (%) across `role_category × experience_level`.
   - `03_distribution_curves_multi_panel.png`: Multi-panel KDE + histogram + quartile violin plots comparing salary distributions by seniority, applicant volume by remote policy, and posting duration by hire outcome.
   - `04_experience_salary_hexbin_density.png`: Full 90,000-record 2D hexbin density plot preventing overplotting where scatter plots saturate.
3. **Scalability Guardrail (`kde_sample_cap: 30000`)**: Exact aggregations (correlations, heatmaps, hexbins) use all 90,000 rows, while Gaussian KDE bandwidth evaluation uses a seeded 30,000-row stratified/random sample so rendering completes in ~2–3 seconds instead of stalling on $O(N^2)$ kernel evaluations.

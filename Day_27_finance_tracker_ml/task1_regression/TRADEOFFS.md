# Trade-offs report - Task 1

| Choice | Benefit | Cost / what we gave up |
|---|---|---|
| Linear regression | Fast, explainable, hard to overfit | Cannot capture non-linear effects (e.g. location premiums) |
| Synthetic data default | One-command run, reproducible | Metrics reflect the generator, not the real market. Use real CSV for real conclusions |
| Single train/test split | Simple and fast | One split is noisier than k-fold cross-validation |
| Strict validation (fail fast) | Bad data never silently trains a model | A single bad row rejects the whole file (no auto-cleaning) |
| JSON config (stdlib) | No extra dependency | No comments in JSON; less expressive than YAML |
| joblib model file | Easy reload | Loading a joblib file from an untrusted source can run code, see SECURITY.md |
| Mean baseline only | Cheap sanity check | Not compared against Ridge/trees |

## Possible next steps
Cross-validation, Ridge/Lasso, residual plots, a `predict` CLI, real dataset adapter.

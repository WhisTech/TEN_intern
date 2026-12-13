# Design notes - Task 2 (Sentiment classification)

## Flow
`cli.py` -> `config.py` -> `pipeline.py` -> `data.py` (generate/load + validate) -> `model.py` (TF-IDF + SVM / Decision Tree) -> `outputs.py` (new run folder).

## Decisions
- **TF-IDF + LinearSVC (SVM):** the standard strong baseline for text. Linear SVMs scale well to many sparse features and 75k documents. Uses uni+bi-grams so "not happy" style pairs are captured.
- **Decision tree as the second option:** explainable, but slower on sparse text and prone to overfitting, so it uses fewer features (`tree_max_features`), a depth limit and `min_samples_leaf`.
- **`model: both` by default:** the report compares them side by side on the same split.
- **Baseline:** majority-class accuracy, so accuracy is never reported without context.
- **Stratified split:** every class appears in train and test in the same proportion.
- **Strict validation:** types, empty text, length limit, label set, per-class minimum.
- **CSV read as strings, blanks preserved:** stops pandas silently turning words like "NA" or blanks into NaN, and lets us give clear errors.
- **Synthetic data is deliberately imperfect:** 15% of notes contain a phrase from another class and 3% of labels are flipped, so scores are realistic rather than 100%.
- **Settings outside code, never-overwritten timestamped outputs, per-step timings:** same pattern as Task 1.

## Scaling to 75,000 records
Data generation is a single Python loop (75k iterations, cheap). TF-IDF and LinearSVC are sparse-matrix operations. The tree is the slowest step, bounded by `tree_max_depth` and `tree_max_features`. Per-step timings (`svm_fit`, `tree_fit`, ...) show exactly where time goes.

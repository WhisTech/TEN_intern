# Trade-offs report - Task 2

| Choice | Benefit | Cost / what we gave up |
|---|---|---|
| LinearSVC + TF-IDF | Fast, accurate on text, scales to 75k+ | Linear boundary; no probabilities (would need calibration) |
| Decision tree option | Easy to explain, handles feature interactions | Slower, lower accuracy on sparse text, overfits without limits |
| Limit tree to 3000 features | Keeps training time reasonable | May lose rare but useful words |
| Bigrams for SVM | Captures short phrases | Bigger feature space, more memory |
| Synthetic template data | One-command run, reproducible, no downloads | Vocabulary is tiny, so scores overstate real-world accuracy. Use `--input` with real notes |
| Strict validation | Bad data never trains silently | One bad row rejects the file |
| Single train/test split | Simple and fast | Noisier than cross-validation |
| English-style tokenisation | Simple | Hindi/Hinglish notes need a different tokenizer or character n-grams |
| joblib model files | Easy to reload | Pickle risk if loading untrusted files (see SECURITY.md) |

## Possible next steps
Cross-validation, character n-grams for Hinglish, calibrated probabilities, a `predict` CLI, real labelled data.

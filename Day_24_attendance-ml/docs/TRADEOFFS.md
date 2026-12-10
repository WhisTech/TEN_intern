# Trade-offs report

| Decision | Benefit | Cost / risk | Mitigation |
|----------|---------|-------------|------------|
| Dedupe prompts, personalise only the student id | 60,000 notices in seconds; model runs ~22 times | Same-bucket students get identical wording | `PORTAL_BUCKET_SIZE=1` gives finer buckets (more prompts); sampling could be added per record |
| Greedy decoding | Reproducible, testable | Less varied text | Enable sampling if variety matters |
| `distilgpt2` default | Small, fast on CPU | Generic, sometimes odd text | Swap model via `PORTAL_HF_MODEL`; output is sanitised and length-capped either way |
| Light MLP instead of a CNN | Trains in seconds on CPU, easy to reason about | ~97–98% on MNIST vs ~99% for a small CNN | Swap `DigitMLP` for a CNN behind the same `predict_digits` API |
| Whole dataset in memory (uint8) | No DataLoader overhead, ~47 MB | Won't scale to millions of images | Switch to a streaming DataLoader if `PORTAL_MAX_RECORDS` is raised a lot |
| Synthetic/stub modes | Tests and CI work offline and fast | Synthetic accuracy is meaningless | Clearly labelled in output (`data_source`) and README |
| Version ranges in `requirements.txt` | Works across Python/CUDA setups | Builds not bit-for-bit reproducible | Pin with a lock file (`pip freeze`) for production; pip-audit runs in CI |
| `trust_remote_code=False` | No arbitrary code from model repos | Some custom-architecture models won't load | Review and vendor such a model deliberately |
| pip-audit is non-blocking in CI | Unrelated CVEs don't block pushes | A real vulnerability could be ignored | Review the CI log; make it blocking once stable |
| Tests don't download real MNIST/distilgpt2 | Fast, offline, deterministic CI | Real-data accuracy isn't asserted in CI | Run `./run.sh` locally for real-data numbers |

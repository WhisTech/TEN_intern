# Design notes

**Structure.** `config.py` (settings) → `mlp.py` / `generation.py` (one module per task) → `cli.py` (one entry point). Each task exposes small pure functions (`validate_*`, `train`, `predict_digits`, `generate_notices`) plus one `run_*` function that adds timing.

**MLP.** 784‑128‑64‑10 with ReLU and 10% dropout (~109k parameters), Adam, cross-entropy. No DataLoader: the 60,000 images fit in memory as uint8, so manual mini-batching is simpler and faster on CPU. Normalisation (MNIST mean/std) is done per batch so no 188 MB float copy is created.

**Transformer pipeline.** `pipeline("text-generation")` with greedy decoding (`do_sample=False`) so output is reproducible. Left padding + EOS as pad token are required for batched generation with GPT-2 style models. The pipeline is injectable (`pipe=` argument), which lets tests use fakes and a stub without downloads.

**Scaling to 60,000.** Prompts depend only on (rounded attendance %, status). We dedupe prompts, run the model once per unique prompt, then fan out. Cost is O(unique prompts), not O(records).

**Settings outside code.** Environment variables → frozen `Settings` dataclass with validation. CLI flags only override a few for convenience.

**Errors.** `PortalError` subclasses carry exit codes; the CLI prints one-line errors, `--debug` re-raises.

**Offline/CI.** `--synthetic` (fake digits) and `--stub` (template generator) let everything run with no network. A tiny random GPT-2 built in `tests/conftest.py` exercises the real HF code path offline.

**Timing.** `Timings.measure()` context manager per stage → `reports/summary.json`.

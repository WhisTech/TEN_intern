# Student Attendance Portal – ML Services (Day 24)

Two small ML features for the portal, built and run together on **60,000 records**:

| Task | What it does | Portal use-case |
|------|--------------|-----------------|
| **1. PyTorch MLP** | Light 784‑128‑64‑10 network that classifies MNIST digits | Read handwritten roll-number digits from scanned attendance sheets |
| **2. Transformers pipeline** | HuggingFace `text-generation` pipeline (default `distilgpt2`) writes a short notice per student | Auto-generate attendance notices |

## Run it (one command)

```bash
./run.sh
```

This creates a virtualenv, installs dependencies, runs all tests, then runs both tasks on 60,000 records
and prints a timing table. Results go to `reports/` (`summary.json`, `notices.csv`, `mlp.pt`).

Useful variations:

```bash
SKIP_TESTS=1 ./run.sh                 # skip the test run
./run.sh --synthetic --stub           # fully offline (fake digits + template text generator)
make run | make test | make security  # same things via make
docker build -t attendance-ml-portal . && docker run --rm attendance-ml-portal
```

Requires Python 3.10+. First run downloads MNIST (~11 MB) and `distilgpt2` (~350 MB); use `--synthetic --stub` if offline.

## How 60,000 records are handled

* **MLP**: trains on all 60,000 MNIST training images, then classifies all 60,000 again in batches of 2,048. Data stays as `uint8` in memory (~47 MB) and is normalised per batch.
* **Transformer**: 60,000 attendance records are generated, but students with the same status and the same rounded attendance % share one prompt. The model runs once per **unique** prompt (about 22), and the result is fanned out to every matching record (only the student id differs). This is what makes 60,000 records fast on a CPU. See `docs/TRADEOFFS.md`.

## Timings

Every stage is timed and saved in `reports/summary.json`. Measured in a 1‑CPU-core sandbox with
`./run.sh --synthetic --stub` (3 epochs, 60,000 records):

| Stage | Time |
|-------|------|
| MLP training (60,000 records, 3 epochs) | **2.8 s** |
| MLP classify all 60,000 records | 0.15 s |
| Build 60,000 attendance records | 0.13 s |
| Generate 60,000 notices (stub model, 22 unique prompts) | 0.07 s |
| Write 60,000-row CSV | 0.08 s |

**Honest note:** the sandbox had no internet, so these numbers use synthetic digits (same tensor size as MNIST, so training time is comparable) and the stub generator. The real MNIST download and the real `distilgpt2` generation were **not** measured here – `./run.sh` prints those on your machine. The accuracy shown for synthetic data (100%) is meaningless; real MNIST gives roughly 97% with this model.

## Settings (outside the code)

All settings are environment variables prefixed `PORTAL_` – copy `.env.example` to `.env` and edit
(records, epochs, model name, batch sizes, output folder, …). Invalid values fail early with a clear message.

## Project layout

```
src/portal/   config.py  errors.py  timing.py  mlp.py  generation.py  cli.py
tests/        config, MLP, generation, CLI + 60k end-to-end test
docs/         DESIGN_NOTES.md, TRADEOFFS.md
.github/workflows/ci.yml   tests + security scan on every push
run.sh  Makefile  Dockerfile  .env.example  requirements*.txt
```

## Input checks & error handling

* Images: must be `(N,28,28)` or `(N,784)`, uint8 or float in [0,1], finite, non-empty. Labels: integers 0–9, same length.
* Attendance records: valid id pattern, no duplicates, `0 ≤ present ≤ total`, `1 ≤ total ≤ 366`.
* Settings: type, range and allow-list checks (`config.py`).
* Errors are clean messages with exit codes: `2` config, `3` bad input, `4` data/IO, `5` model. Add `--debug` for a traceback.

## Tests

```bash
make test        # 57 tests incl. edge cases (empty, NaN, wrong shapes, duplicates, corrupt checkpoint, bad model output…)
```

The real transformers pipeline is tested offline with a tiny random GPT‑2 built on the fly. CI (`.github/workflows/ci.yml`) runs tests, a bandit scan, a dependency audit and a 60k smoke run on **every push**.

## Security checklist

* `trust_remote_code=False` – model repos can never run their own code.
* Model ids validated against a strict pattern; `PORTAL_HF_REVISION` lets you pin a commit; `PORTAL_HF_OFFLINE=true` blocks network use.
* Checkpoints are `state_dict` only and loaded with `torch.load(weights_only=True)` (no pickle code execution).
* MNIST downloads are md5-verified by torchvision.
* Generated text is treated as untrusted: control characters stripped, length capped, CSV formula-injection guarded.
* No secrets in code; no real student data (records are synthetic); Docker image runs as non-root.
* `make security` runs bandit (0 findings at medium+) and pip-audit.

## Limits

The default `distilgpt2` is tiny, so notices are generic. For better text set `PORTAL_HF_MODEL` to an
instruction-tuned model (e.g. `Qwen/Qwen2.5-0.5B-Instruct`). MNIST digits are clean, centred and 28×28;
real scanned sheets need preprocessing first.

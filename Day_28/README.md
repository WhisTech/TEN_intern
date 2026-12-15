# Day 28 — Personal Finance Tracker: PyTorch MLP + Transformers

A **non-destructive add-on** intended to be copied into an existing tracker repository. All files are inside `day28/`; existing project files are not replaced.

## Tasks included

### Task 1 — PyTorch MLP / MNIST
- Lightweight fully connected MLP for 28×28 handwritten digit classification.
- Official MNIST train and test splits.
- Configurable 80,000-example training workload: 60,000 original training images plus 20,000 deterministic augmented views. These views are derived from training data and are **not 20,000 independent new records**.
- Timing for data preparation, training, evaluation, total runtime, and examples/second.
- CPU/CUDA selection and checkpoint saving.

MNIST digit recognition is a deep-learning skill demonstration, not a finance transaction classifier.

### Task 2 — Hugging Face Transformers
- Local Hugging Face `text-generation` pipeline using `distilgpt2` by default.
- Generates a short narrative from aggregate income, expenses, remaining balance, savings goal, and savings rate.
- No raw transaction descriptions or personal identifiers are passed to the model.
- First run downloads model weights; later runs can use the local cache.

Generated text can be inaccurate. It is not financial advice and must be reviewed.

## Structure

```text
day28/
├── README.md
├── requirements.txt
├── config.yaml
├── .env.example
├── .gitignore
├── run.py
├── src/day28/
│   ├── __init__.py
│   ├── config.py
│   ├── validation.py
│   ├── mnist_mlp.py
│   └── finance_text.py
└── tests/
    ├── test_validation.py
    └── test_config.py
```

## Setup

Python 3.10–3.12 is recommended. PyTorch and torchvision builds must be compatible with your OS and CUDA setup. If installation from `requirements.txt` fails, install the matching pair using the official PyTorch installation selector first.

From the `day28/` directory:

```bash
python -m venv .venv
```

Windows PowerShell:
```powershell
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

macOS/Linux:
```bash
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Production-style one-command run

From `day28/`:

```bash
python run.py all
```

This trains and evaluates the MLP, then runs a sample text-generation request. The first run may download MNIST and the Hugging Face model.

Individual commands:

```bash
python run.py mnist
python run.py generate --income 50000 --expenses 32000 --savings-goal 10000
```

## 80,000-record workload and timing

MNIST contains 60,000 official training images and 10,000 official test images. This implementation presents 80,000 training examples by using all 60,000 original training images plus 20,000 augmented views sampled only from the training split. The official test set is never used for training.

The 80,000 count is the number of examples presented to the model, **not 80,000 independent original records**. State this clearly in your submission.

The run prints:
- data preparation time
- training time
- evaluation time
- total elapsed time
- training examples per second
- official test accuracy

Do not invent or reuse timing numbers. Record the values from your own machine. Runtime varies by CPU/GPU, batch size, storage, and cached downloads.

## Configuration

Edit `config.yaml`; avoid hardcoding operational settings:
- `training_records`, `batch_size`, `epochs`, `learning_rate`
- `hidden_sizes`, `seed`, `device`
- model name, generation length, temperature, top-p
- dataset, output, and model-cache directories

`device: auto` chooses CUDA when available, otherwise CPU.

## Input checks and error handling

- Financial inputs must be finite, non-negative numbers.
- Income must be greater than zero.
- Expenses cannot exceed income in this demonstration.
- Savings goal cannot exceed income.
- Generation length, temperature, top-p, YAML structure, and training configuration are validated.
- Missing dependencies, failed dataset/model downloads, unavailable CUDA, and checkpoint-write failures produce actionable errors.

## Tests (included, not executed)

Unit tests are provided for config loading and financial input validation. They have **not** been run while preparing this ZIP.

Run locally:
```bash
python -m pytest -q
```

Before every push, run the tests and both application paths:
```bash
python run.py mnist
python run.py generate --income 50000 --expenses 32000 --savings-goal 10000
```

## Security and privacy

- Never pass names, account numbers, phone numbers, addresses, card details, or raw transaction descriptions to the language model.
- This generator accepts numeric aggregates and builds its own prompt.
- Keep `.env`, datasets, model caches, logs, and checkpoints out of Git.
- Do not load untrusted `.pt` or `.pth` checkpoints. PyTorch checkpoint formats can use unsafe pickle deserialization.
- No API key is required. The default model download uses Hugging Face Hub on first use.
- Treat generated narratives as untrusted suggestions, not accounting records or financial advice.

## Design notes and trade-offs

| Choice | Benefit | Trade-off |
|---|---|---|
| MLP rather than CNN | Small, easy-to-understand model | Usually less accurate than a CNN on image data |
| MNIST | Standard reproducible benchmark | Not representative of finance transactions |
| 80k via train-only augmentation | Meets requested workload without test leakage | Derived views are correlated |
| DistilGPT-2 | Relatively small local generation model | May produce weak or inaccurate text |
| Aggregate-only prompt | Reduces exposure of sensitive data | Cannot explain individual transactions |
| YAML settings | Separates configuration from source | Invalid config stops startup |

## Limitations

- The MLP classifies digits; it does not categorize transactions or forecast spending.
- A real finance classifier needs labelled transaction data and a task-specific objective.
- Text generation may hallucinate; validate all figures against the tracker itself.
- First-time downloads require network access.
- Timings are hardware-dependent.
- This add-on does not modify the existing UI, database, authentication, or tracker workflow.

## Submission report template

Fill this with your actual run results:

```text
Machine / CPU:
GPU:
Python / PyTorch:
Training examples presented: 80,000 (60,000 original + 20,000 augmented views)
Epochs:
Batch size:
Data preparation time:
Training time:
Evaluation time:
Total time:
Throughput (examples/second):
Official test accuracy:
Transformer model:
Generation latency:
Security review:
Limitations / trade-offs:
```

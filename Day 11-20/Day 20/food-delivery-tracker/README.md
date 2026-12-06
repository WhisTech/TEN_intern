# Food Delivery Tracker — Day 20

## Task 1: PyTorch MLP digit classification
A small multilayer perceptron classifies MNIST handwritten digits (0–9).
The program uses a configurable 40,000-image subset, an 80/20 train/test split,
and reports accuracy, training time, inference time, and device.

## Task 2: Hugging Face Transformer sequence generation
A local Hugging Face `text-generation` pipeline generates continuations for
40,000 synthetic food-delivery status prompts. The default model is
`sshleifer/tiny-gpt2`, chosen to keep the demonstration lightweight. It is not
a production-quality customer messaging model.

## Setup (Windows PowerShell)
Run from this project directory:
```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python main.py
```

## Setup (macOS/Linux)
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python main.py
```

The first run downloads MNIST and the Hugging Face model. Internet access is
required for those initial downloads. Subsequent runs normally use local caches.

## Configuration
Settings are in `config/settings.py` and can be overridden using environment
variables, for example in PowerShell:
```powershell
$env:MNIST_RECORDS="40000"
$env:MNIST_EPOCHS="3"
$env:TRANSFORMER_RECORDS="40000"
$env:TRANSFORMER_BATCH_SIZE="16"
python main.py
```

## Tests
```powershell
python -m unittest discover -s tests -v
```
Tests validate the MLP output shape and input checks. Transformer tests mock
the model pipeline, so tests do not download a model or require network access.

## Output
`reports/day20_performance.json` records measured metrics and timings.
MNIST training timing excludes dataset download. Transformer generation timing
excludes model download and model initialization. Timings depend on hardware,
runtime, and system load; record the actual output from your machine.

## Design notes and trade-offs
- MLP: a small 784 → 128 → 64 → 10 network with ReLU and dropout. It is
  intentionally simple and trains on a subset rather than all 60,000 images.
- Transformer: batched `text-generation` pipeline on CPU by default for
  portability. Processing 40,000 generated sequences can take a long time.
  Lower `TRANSFORMER_RECORDS` for a quick smoke test; restore 40,000 for the
  required benchmark.
- `sshleifer/tiny-gpt2` is a tiny demonstration model. Its generated text may
  be incoherent and must not be sent to customers. Replace it with a vetted,
  task-appropriate model and evaluate quality, latency, and cost before use.
- Model download/loading time is excluded from reported training/generation
  timings and should be measured separately for deployment planning.

## Input validation and security
Input record counts and training/generation parameters are validated. The
pipeline does not enable `trust_remote_code`. Use only trusted model repositories,
review model licenses, pin an immutable model revision for production, and keep
private delivery/customer data out of prompts and source control. Review
dependency versions and run security scanning before deployment.

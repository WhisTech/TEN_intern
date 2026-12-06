import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
REPORTS_DIR = PROJECT_ROOT / "reports"

RANDOM_STATE = int(os.getenv("RANDOM_STATE", "42"))
MNIST_RECORDS = int(os.getenv("MNIST_RECORDS", "40000"))
MNIST_EPOCHS = int(os.getenv("MNIST_EPOCHS", "3"))
MNIST_BATCH_SIZE = int(os.getenv("MNIST_BATCH_SIZE", "128"))
MNIST_LEARNING_RATE = float(os.getenv("MNIST_LEARNING_RATE", "0.001"))

TRANSFORMER_RECORDS = int(os.getenv("TRANSFORMER_RECORDS", "40000"))
TRANSFORMER_BATCH_SIZE = int(os.getenv("TRANSFORMER_BATCH_SIZE", "16"))
TRANSFORMER_MAX_NEW_TOKENS = int(os.getenv("TRANSFORMER_MAX_NEW_TOKENS", "12"))
TRANSFORMER_MODEL = os.getenv("TRANSFORMER_MODEL", "sshleifer/tiny-gpt2")

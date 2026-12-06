import json

from config.settings import (
    DATA_DIR,
    MNIST_BATCH_SIZE,
    MNIST_EPOCHS,
    MNIST_LEARNING_RATE,
    MNIST_RECORDS,
    RANDOM_STATE,
    REPORTS_DIR,
    TRANSFORMER_BATCH_SIZE,
    TRANSFORMER_MAX_NEW_TOKENS,
    TRANSFORMER_MODEL,
    TRANSFORMER_RECORDS,
)
from models.mlp_mnist import train_mnist
from models.transformer_generation import generate_updates


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    print("\\n=== FOOD DELIVERY TRACKER: DAY 20 ===")
    print("\\n[Task 1] PyTorch MLP on MNIST")
    mlp_results = train_mnist(
        data_dir=DATA_DIR,
        records=MNIST_RECORDS,
        epochs=MNIST_EPOCHS,
        batch_size=MNIST_BATCH_SIZE,
        learning_rate=MNIST_LEARNING_RATE,
        random_state=RANDOM_STATE,
    )
    print(json.dumps(mlp_results, indent=2))

    print("\\n[Task 2] Hugging Face Transformer sequence generation")
    transformer_results = generate_updates(
        records=TRANSFORMER_RECORDS,
        batch_size=TRANSFORMER_BATCH_SIZE,
        max_new_tokens=TRANSFORMER_MAX_NEW_TOKENS,
        model_name=TRANSFORMER_MODEL,
    )
    print(json.dumps(transformer_results, indent=2))

    report = {"mlp_mnist": mlp_results, "transformer_generation": transformer_results}
    report_path = REPORTS_DIR / "day20_performance.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\\nSaved report: {report_path}")
    print("Day 20 run completed.")


if __name__ == "__main__":
    main()

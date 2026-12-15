from __future__ import annotations
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from day28.config import load_config
from day28.validation import validate_financial_inputs
from day28.mnist_mlp import train_mnist
from day28.finance_text import generate_finance_narrative


def main() -> int:
    parser = argparse.ArgumentParser(description="Day 28 MLP and local transformer demo.")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("all", help="Train MNIST MLP and generate a sample finance narrative.")
    sub.add_parser("mnist", help="Train and evaluate the MNIST MLP.")
    gen = sub.add_parser("generate", help="Generate text from aggregate finance values.")
    gen.add_argument("--income", type=float, required=True)
    gen.add_argument("--expenses", type=float, required=True)
    gen.add_argument("--savings-goal", type=float, default=0.0)
    args = parser.parse_args()

    try:
        cfg = load_config(ROOT / "config.yaml")
        if args.command in {"all", "mnist"}:
            train_mnist(cfg)
        if args.command in {"all", "generate"}:
            values = (
                validate_financial_inputs(50000, 32000, 10000)
                if args.command == "all"
                else validate_financial_inputs(args.income, args.expenses, args.savings_goal)
            )
            print("\\n--- Generated narrative: review before use ---")
            print(generate_finance_narrative(values, cfg))
        return 0
    except (ValueError, RuntimeError, OSError, ImportError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

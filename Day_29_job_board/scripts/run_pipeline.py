#!/usr/bin/env python
"""One-command entry point for the Day 29 job board pipeline."""
import argparse
import json
from job_board.config import load_settings
from job_board.pipeline import run_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate and analyze synthetic job listings")
    parser.add_argument("--records", type=int, help="Number of records (default: config setting)")
    parser.add_argument("--seed", type=int, help="Random seed (default: config setting)")
    parser.add_argument("--input", help="Optional external CSV to validate and analyze instead of generating data")
    parser.add_argument("--config", default="config/settings.yaml", help="Settings YAML path")
    args = parser.parse_args()
    settings = load_settings(args.config)
    report = run_pipeline(
        records=args.records if args.records is not None else int(settings["records"]),
        seed=args.seed if args.seed is not None else int(settings["seed"]),
        output_csv=settings["output_csv"], report_json=settings["report_json"],
        batch_size=int(settings["batch_size"]), input_csv=args.input,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

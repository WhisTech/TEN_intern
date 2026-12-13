"""Command-line interface. Exit codes: 0 ok, 2 expected error, 1 unexpected error."""
from __future__ import annotations

import argparse
import logging
import sys

from .config import load_settings
from .errors import FinTrackError
from .outputs import create_run_dir, write_outputs
from .pipeline import run_pipeline


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Transaction-note sentiment (SVM / Decision Tree)")
    p.add_argument("--config", help="Path to a settings JSON file")
    p.add_argument("--input", help="Optional CSV with columns text,label (default: synthetic)")
    p.add_argument("--model", choices=["svm", "tree", "both"], help="Which model(s) to train")
    p.add_argument("--n-records", type=int, help="Override number of synthetic records")
    p.add_argument("--seed", type=int, help="Override random seed")
    p.add_argument("--output-dir", help="Override output directory")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        settings = load_settings(
            args.config,
            overrides={
                "model": args.model,
                "n_records": args.n_records,
                "seed": args.seed,
                "output_dir": args.output_dir,
            },
        )
        logging.basicConfig(
            level=getattr(logging, settings.log_level.upper()),
            format="%(asctime)s %(levelname)s %(message)s",
        )
        models, summary = run_pipeline(settings, args.input)
        run_dir = create_run_dir(settings.output_dir)
        write_outputs(run_dir, summary, models)
    except FinTrackError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    except Exception:  # noqa: BLE001 - last-resort guard, full trace goes to stderr
        logging.exception("Unexpected failure")
        return 1

    t = summary["timings_seconds"]
    print(f"Records: {summary['n_records']}")
    for kind, m in summary["results"]["models"].items():
        print(f"[{kind}] accuracy={m['accuracy']:.4f} macro_f1={m['macro_f1']:.4f} "
              f"fit={t[kind + '_fit']}s predict={t[kind + '_predict']}s")
    print(f"Total time: {t['total']} s")
    print(f"Results saved in: {run_dir}")
    return 0

"""One entry point:  python -m portal all   (or: mlp | generate)."""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from dataclasses import replace

from .config import load_settings
from .errors import PortalError
from .timing import Timings

log = logging.getLogger("portal")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="portal", description="Student Attendance Portal - ML tasks (Day 24)")
    p.add_argument("task", choices=["mlp", "generate", "all"], help="which task to run")
    p.add_argument("--records", type=int, help="override PORTAL_RECORDS (default 60000)")
    p.add_argument("--synthetic", action="store_true", help="use synthetic digits instead of downloading MNIST")
    p.add_argument("--stub", action="store_true", help="use the offline stub instead of a HuggingFace model")
    p.add_argument("--debug", action="store_true", help="show full tracebacks")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        s = load_settings()
        if args.records is not None:
            s = replace(s, records=args.records)
        if args.synthetic:
            s = replace(s, use_synthetic=True)
        if args.stub:
            s = replace(s, gen_backend="stub")
        if not 1 <= s.records <= s.max_records:
            from .errors import ConfigError

            raise ConfigError(f"records must be between 1 and {s.max_records}, got {s.records}")
        if s.hf_offline:
            os.environ["HF_HUB_OFFLINE"] = "1"  # must be set before transformers is imported

        timings, result = Timings(), {"records_requested": s.records}
        if args.task in ("mlp", "all"):
            from .mlp import run_mlp

            result["mlp"] = run_mlp(s, timings)
        if args.task in ("generate", "all"):
            from .generation import run_generation

            result["generation"] = run_generation(s, timings)

        result["timings_seconds"] = timings.data
        s.out_path.mkdir(parents=True, exist_ok=True)
        (s.out_path / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps({k: v for k, v in result.items() if k != "timings_seconds"}, indent=2))
        print("\nTimings:\n" + timings.table())
        print(f"\nSaved: {s.out_path / 'summary.json'}")
        return 0
    except PortalError as exc:
        if args.debug:
            raise
        log.error("%s", exc)
        return exc.exit_code
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())

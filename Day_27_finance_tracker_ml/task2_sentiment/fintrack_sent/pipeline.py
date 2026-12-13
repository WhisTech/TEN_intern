"""End-to-end pipeline: get data -> validate -> train -> evaluate -> summary."""
from __future__ import annotations

import logging

from . import data as data_mod
from .config import Settings
from .model import train_and_evaluate
from .timing import Timings

log = logging.getLogger(__name__)


def run_pipeline(settings: Settings, input_path=None):
    """Returns (models, summary). `summary` is JSON-serialisable."""
    timings = Timings()

    if input_path:
        with timings.measure("load_csv"):
            df = data_mod.load_csv(input_path, settings.max_input_mb)
        source = f"csv:{input_path}"
    else:
        with timings.measure("generate"):
            df = data_mod.generate_notes(settings.n_records, settings.seed, settings.label_noise)
        source = f"synthetic(n={settings.n_records}, seed={settings.seed})"

    with timings.measure("validate"):
        df = data_mod.validate_dataframe(
            df, settings.min_records, settings.max_records,
            settings.max_text_chars, settings.min_per_class,
        )

    log.info("Training on %d records (model=%s)", len(df), settings.model)
    models, results = train_and_evaluate(df, settings, timings)
    summary = {
        "n_records": int(len(df)),
        "data_source": source,
        "results": results,
        "timings_seconds": timings.as_dict(),
    }
    return models, summary

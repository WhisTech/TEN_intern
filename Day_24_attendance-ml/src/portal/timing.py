"""Tiny timing helper: every stage is measured and written to reports/timings.json."""
from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Iterator


class Timings:
    def __init__(self) -> None:
        self.data: dict[str, float] = {}

    @contextmanager
    def measure(self, name: str) -> Iterator[None]:
        start = time.perf_counter()
        try:
            yield
        finally:
            self.data[name] = round(time.perf_counter() - start, 4)

    def table(self) -> str:
        width = max((len(k) for k in self.data), default=5)
        return "\n".join(f"  {k:<{width}}  {v:>10.3f} s" for k, v in self.data.items())

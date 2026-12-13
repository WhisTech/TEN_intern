"""Tiny timing helper used to record how long each pipeline step takes."""
from contextlib import contextmanager
from time import perf_counter


class Timings:
    def __init__(self):
        self.steps = {}

    @contextmanager
    def measure(self, name):
        start = perf_counter()
        try:
            yield
        finally:
            self.steps[name] = perf_counter() - start

    def total(self):
        return sum(self.steps.values())

    def as_dict(self):
        out = {k: round(v, 4) for k, v in self.steps.items()}
        out["total"] = round(self.total(), 4)
        return out

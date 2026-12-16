import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Dict, List


@dataclass
class StageTiming:
    stage: str
    duration_sec: float
    records_processed: int = 0

    @property
    def throughput_rows_per_sec(self) -> float:
        if self.duration_sec <= 0 or self.records_processed <= 0:
            return 0.0
        return round(self.records_processed / self.duration_sec, 2)


@dataclass
class PipelineTimer:
    stages: List[StageTiming] = field(default_factory=list)
    _start_total: float = field(default_factory=time.perf_counter)

    @contextmanager
    def measure(self, stage_name: str, records: int = 0):
        t0 = time.perf_counter()
        try:
            yield
        finally:
            dt = time.perf_counter() - t0
            self.stages.append(
                StageTiming(
                    stage=stage_name,
                    duration_sec=round(dt, 4),
                    records_processed=records,
                )
            )

    def summary(self) -> Dict:
        total = round(time.perf_counter() - self._start_total, 4)
        return {
            "total_duration_sec": total,
            "stages": [
                {
                    "stage": s.stage,
                    "duration_sec": s.duration_sec,
                    "records_processed": s.records_processed,
                    "throughput_rows_per_sec": s.throughput_rows_per_sec,
                }
                for s in self.stages
            ],
        }

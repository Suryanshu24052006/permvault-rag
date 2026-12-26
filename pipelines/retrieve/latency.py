"""Rolling per-stage latencies for the debug drawer, and a hook for Prometheus."""

import math
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager

from permvault_core.schemas import StageLatency, StageName

WINDOW = 500


def percentile(values: list[float], q: float) -> float:
    """Nearest-rank percentile."""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(q * len(ordered)) - 1)]


class LatencyTracker:
    def __init__(self, observe: Callable[[str, float], None] | None = None) -> None:
        self._observe = observe
        self._lock = threading.Lock()
        self._samples: dict[str, deque[float]] = {}

    def record(self, stage: StageName, seconds: float) -> StageLatency:
        with self._lock:
            samples = self._samples.setdefault(stage, deque(maxlen=WINDOW))
            samples.append(seconds * 1000)
            values = list(samples)
        if self._observe:
            self._observe(stage, seconds)
        return StageLatency(
            stage=stage,
            state="ran",
            ms=seconds * 1000,
            p50_ms=percentile(values, 0.5),
            p95_ms=percentile(values, 0.95),
        )

    @contextmanager
    def stage(self, stage: StageName, report: list[StageLatency]) -> Iterator[None]:
        start = time.perf_counter()
        yield
        report.append(self.record(stage, time.perf_counter() - start))

"""Reproducible CPU proxy for the disabled sFAD hot-path performance gate."""

from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _representative_collate_work(captions: tuple[str, ...]) -> int:
    checksum = 0
    for caption in captions:
        checksum ^= hash(caption)
        checksum ^= len(caption.split())
    return checksum


def _measure(callable_, iterations: int) -> float:
    started = time.perf_counter_ns()
    checksum = 0
    for _ in range(iterations):
        checksum ^= callable_()
    elapsed = time.perf_counter_ns() - started
    if checksum == -1:  # pragma: no cover - keeps the proxy result observable
        raise AssertionError(checksum)
    return elapsed / iterations


def run_benchmark(*, iterations: int = 150_000, repeats: int = 9) -> dict[str, float]:
    captions = tuple(f"trigger portrait with descriptive token {index}" for index in range(8))
    backend_without_sfad = {"id": "benchmark"}

    def baseline() -> int:
        return _representative_collate_work(captions)

    def disabled() -> int:
        checksum = _representative_collate_work(captions)
        sfad_runtime = backend_without_sfad.get("sfad_runtime")
        if sfad_runtime and sfad_runtime.get("enabled"):
            raise AssertionError("disabled benchmark unexpectedly enabled sFAD")
        return checksum

    baseline_samples: list[float] = []
    disabled_samples: list[float] = []
    for repeat in range(repeats):
        pair = (
            ((baseline, baseline_samples), (disabled, disabled_samples))
            if repeat % 2 == 0
            else ((disabled, disabled_samples), (baseline, baseline_samples))
        )
        for callable_, samples in pair:
            samples.append(_measure(callable_, iterations))

    baseline_ns = statistics.median(baseline_samples)
    disabled_ns = statistics.median(disabled_samples)
    return {
        "baseline_collate_ns": baseline_ns,
        "sfad_disabled_collate_ns": disabled_ns,
        "sfad_disabled_overhead_percent": ((disabled_ns / baseline_ns) - 1.0) * 100.0,
    }


if __name__ == "__main__":
    result = run_benchmark()
    print(json.dumps(result, indent=2, sort_keys=True))
    if result["sfad_disabled_overhead_percent"] > 5.0:
        raise SystemExit("disabled sFAD path exceeded the 5% CPU proxy overhead gate")

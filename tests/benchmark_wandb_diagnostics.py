"""Reproducible CPU proxy for the W&B diagnostics disabled-path performance gate."""

from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simpletuner.helpers.training.diagnostics import DiagnosticNamespace, DiagnosticsCollector
from simpletuner.helpers.training.trainer import Trainer
from simpletuner.helpers.training.wandb_diagnostics import WandbDiagnosticsSink


class _Tracker:
    name = "wandb"
    tracker = SimpleNamespace(id="benchmark")

    @staticmethod
    def log(_payload, *, step):
        return step


class _Accelerator:
    is_main_process = True
    trackers = [_Tracker()]


def _proxy_work() -> int:
    total = 0
    for value in range(96):
        total += ((value * 17) ^ (value >> 2)) % 101
    return total


def _measure(callable_, iterations: int) -> float:
    started = time.perf_counter_ns()
    checksum = 0
    for _ in range(iterations):
        checksum ^= callable_()
    elapsed = time.perf_counter_ns() - started
    if checksum < 0:  # pragma: no cover - prevents accidental dead-code rewrites
        raise AssertionError(checksum)
    return elapsed / iterations


def run_benchmark(*, iterations: int = 100_000, repeats: int = 9) -> dict[str, float]:
    trainer = object.__new__(Trainer)
    trainer.wandb_artifact_manager = None

    def baseline_step() -> int:
        return _proxy_work()

    def artifacts_disabled_step() -> int:
        result = _proxy_work()
        trainer._poll_wandb_checkpoint_artifacts()
        return result

    baseline_samples = []
    disabled_samples = []
    for repeat in range(repeats):
        pair = (
            ((baseline_step, baseline_samples), (artifacts_disabled_step, disabled_samples))
            if repeat % 2 == 0
            else ((artifacts_disabled_step, disabled_samples), (baseline_step, baseline_samples))
        )
        for callable_, samples in pair:
            samples.append(_measure(callable_, iterations))

    baseline_ns = statistics.median(baseline_samples)
    disabled_ns = statistics.median(disabled_samples)

    sink = WandbDiagnosticsSink(_Accelerator(), enabled=True)
    snapshots = []
    for step in range(1, 10_001):
        collector = DiagnosticsCollector(step=step)
        collector.contribute(DiagnosticNamespace.TRAIN, {"loss": 0.25})
        snapshots.append(collector.snapshot())
    started = time.perf_counter_ns()
    for snapshot in snapshots:
        sink.emit(snapshot)
    scalar_ns = (time.perf_counter_ns() - started) / len(snapshots)

    return {
        "baseline_step_ns": baseline_ns,
        "artifacts_disabled_step_ns": disabled_ns,
        "artifacts_disabled_overhead_percent": ((disabled_ns / baseline_ns) - 1.0) * 100.0,
        "wandb_scalar_emit_ns": scalar_ns,
    }


if __name__ == "__main__":
    result = run_benchmark()
    print(json.dumps(result, indent=2, sort_keys=True))
    if result["artifacts_disabled_overhead_percent"] > 5.0:
        raise SystemExit("disabled W&B artifact path exceeded the 5% CPU proxy overhead gate")

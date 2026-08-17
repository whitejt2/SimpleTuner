"""Tracker-neutral, bounded training diagnostics.

Training components contribute scalar mappings under stable namespaces.  This
module deliberately has no tracker imports so the same immutable snapshot can
feed W&B, TensorBoard, webhooks, or tests without coupling the hot path to any
one SDK.
"""

from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import Any, Iterable, Mapping, MutableMapping, Optional


logger = logging.getLogger(__name__)

DEFAULT_MAX_METRICS = 256
MAX_METRIC_NAME_LENGTH = 128
_INVALID_NAME_RUN = re.compile(r"[^a-z0-9]+")
_UNDERSCORE_RUN = re.compile(r"_+")

DiagnosticScalar = bool | int | float | str


class DiagnosticNamespace(str, Enum):
    """Stable top-level groups used by tracker sinks."""

    TRAIN = "train"
    OPTIMIZER = "optimizer"
    PERFORMANCE = "performance"
    DATA = "data"
    CACHE = "cache"
    GPU = "gpu"
    RUNTIME = "runtime"
    VALIDATION = "validation"
    CREPA = "crepa"
    IDENTITY = "identity"
    DENSE = "dense"
    SFAD = "sfad"
    TIMING = "timing"
    AUXILIARY = "auxiliary"


def _canonical_segment(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("diagnostic metric name segments must be non-empty strings")
    if len(value) > MAX_METRIC_NAME_LENGTH:
        raise ValueError(f"diagnostic metric name exceeds {MAX_METRIC_NAME_LENGTH} characters")
    canonical = _UNDERSCORE_RUN.sub("_", _INVALID_NAME_RUN.sub("_", value.strip().lower())).strip("_")
    if not canonical:
        raise ValueError("diagnostic metric name has no usable characters")
    return canonical


def _normalize_scalar(value: Any) -> Optional[DiagnosticScalar]:
    if not isinstance(value, (bool, int, float, str)):
        item = getattr(value, "item", None)
        if callable(item):
            try:
                value = item()
            except Exception:
                return None
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, str):
        return value
    return None


def _is_nonfinite_numeric(value: Any) -> bool:
    return isinstance(value, float) and not math.isfinite(value)


def _flatten_mapping(
    mapping: Mapping[str, Any],
    *,
    path: tuple[str, ...] = (),
) -> Iterable[tuple[tuple[str, ...], Any]]:
    canonical_items = sorted(
        ((_canonical_segment(key), value) for key, value in mapping.items()),
        key=lambda item: item[0],
    )
    for key, value in canonical_items:
        current_path = (*path, key)
        if isinstance(value, Mapping):
            yield from _flatten_mapping(value, path=current_path)
        else:
            yield current_path, value


@dataclass(frozen=True, slots=True)
class DiagnosticsSnapshot:
    """An immutable set of scalar metrics for one explicit global step."""

    step: int
    metrics: Mapping[str, DiagnosticScalar]
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "metrics": dict(self.metrics),
            "warnings": list(self.warnings),
        }


class DiagnosticsCollector:
    """Accumulate a bounded diagnostics snapshot from independent components."""

    def __init__(self, *, step: int, max_metrics: int = DEFAULT_MAX_METRICS) -> None:
        if isinstance(step, bool) or not isinstance(step, int) or step < 0:
            raise ValueError("diagnostic step must be a non-negative integer")
        if isinstance(max_metrics, bool) or not isinstance(max_metrics, int) or max_metrics <= 0:
            raise ValueError("max_metrics must be a positive integer")
        self.step = step
        self.max_metrics = max_metrics
        self._metrics: MutableMapping[str, DiagnosticScalar] = {}
        self._warnings: list[str] = []

    def _warn(self, message: str) -> None:
        logger.warning(message)
        self._warnings.append(message)

    def contribute(self, namespace: DiagnosticNamespace | str, values: Optional[Mapping[str, Any]]) -> None:
        if values is None:
            return
        if not isinstance(values, Mapping):
            raise TypeError("diagnostic contribution must be a mapping")
        namespace_value = namespace.value if isinstance(namespace, DiagnosticNamespace) else _canonical_segment(namespace)
        flattened = list(_flatten_mapping(values))
        for path, raw_value in flattened:
            if len(self._metrics) >= self.max_metrics:
                self._warn(
                    f"diagnostic metric cardinality exceeded {self.max_metrics}; remaining metrics were dropped"
                )
                break
            metric_name = "/".join((namespace_value, *path))
            if len(metric_name) > MAX_METRIC_NAME_LENGTH:
                raise ValueError(f"diagnostic metric name exceeds {MAX_METRIC_NAME_LENGTH} characters: {metric_name!r}")
            if metric_name in self._metrics:
                raise ValueError(f"duplicate diagnostic metric: {metric_name}")
            normalized = _normalize_scalar(raw_value)
            if normalized is None:
                reason = "non-finite" if _is_nonfinite_numeric(raw_value) else "unsupported"
                self._warn(f"dropped {reason} diagnostic metric {metric_name}")
                continue
            self._metrics[metric_name] = normalized

    def contribute_ranked(
        self,
        namespace: DiagnosticNamespace | str,
        rank_values: Iterable[Mapping[str, Any]],
        *,
        reductions: Optional[Mapping[str, str]] = None,
    ) -> None:
        self.contribute(namespace, reduce_rank_metrics(rank_values, reductions=reductions))

    def snapshot(self) -> DiagnosticsSnapshot:
        return DiagnosticsSnapshot(
            step=self.step,
            metrics=MappingProxyType(dict(self._metrics)),
            warnings=tuple(self._warnings),
        )


def _rank_scalar(metric_name: str, value: Any) -> Optional[DiagnosticScalar]:
    normalized = _normalize_scalar(value)
    if normalized is None:
        reason = "non-finite" if _is_nonfinite_numeric(value) else "unsupported"
        logger.warning("dropped %s rank diagnostic value for %s", reason, metric_name)
    return normalized


def reduce_rank_metrics(
    rank_values: Iterable[Mapping[str, Any]],
    *,
    reductions: Optional[Mapping[str, str]] = None,
) -> Mapping[str, DiagnosticScalar]:
    """Reduce scalar mappings from multiple ranks into one deterministic mapping.

    Numeric values default to a mean. Identical bool/string metadata is retained
    once; conflicting metadata requires an explicit ``rank0`` policy.
    Missing values are ignored, which keeps optional per-rank sources usable.
    """

    ranks = list(rank_values)
    if any(not isinstance(values, Mapping) for values in ranks):
        raise TypeError("rank diagnostics must be mappings")
    policies = dict(reductions or {})
    supported_policies = {"mean", "sum", "min", "max", "rank0"}
    unknown_policies = set(policies.values()) - supported_policies
    if unknown_policies:
        raise ValueError(f"unsupported diagnostic reduction: {sorted(unknown_policies)[0]}")

    names = sorted({name for values in ranks for name in values})
    reduced: dict[str, DiagnosticScalar] = {}
    for name in names:
        _canonical_segment(name)
        normalized_values = [
            normalized
            for values in ranks
            if name in values
            for normalized in [_rank_scalar(name, values[name])]
            if normalized is not None
        ]
        if not normalized_values:
            continue
        policy = policies.get(name)
        if policy == "rank0":
            reduced[name] = normalized_values[0]
            continue

        numeric_values = [
            float(value) for value in normalized_values if isinstance(value, (int, float)) and not isinstance(value, bool)
        ]
        if len(numeric_values) == len(normalized_values):
            effective_policy = policy or "mean"
            if effective_policy == "mean":
                value = sum(numeric_values) / len(numeric_values)
            elif effective_policy == "sum":
                value = sum(numeric_values)
            elif effective_policy == "min":
                value = min(numeric_values)
            elif effective_policy == "max":
                value = max(numeric_values)
            else:
                raise ValueError(f"unsupported numeric diagnostic reduction for {name}: {effective_policy}")
            reduced[name] = value
            continue

        if policy is not None:
            raise ValueError(f"reduction {policy!r} requires numeric rank values for {name}")
        first = normalized_values[0]
        if any(value != first or type(value) is not type(first) for value in normalized_values[1:]):
            raise ValueError(f"non-numeric rank values conflict for {name}; use rank0 reduction explicitly")
        reduced[name] = first

    return MappingProxyType(reduced)


__all__ = [
    "DEFAULT_MAX_METRICS",
    "DiagnosticNamespace",
    "DiagnosticsCollector",
    "DiagnosticsSnapshot",
    "reduce_rank_metrics",
]

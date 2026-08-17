"""Precomputed Sapiens2 identity targets for decoded-x0 regularization."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

import torch

from simpletuner.helpers.training.auxiliary_cache import (
    AuxiliaryCacheKey,
    AtomicTensorCache,
    ProgressHeartbeat,
)
from simpletuner.helpers.training.sapiens2 import Sapiens2PretrainTeacher


IDENTITY_CACHE_SCHEMA_VERSION = 1


@dataclass(frozen=True, slots=True)
class IdentityTargetRequest:
    source_fingerprint: str
    transform: Mapping
    image: torch.Tensor

    def __post_init__(self) -> None:
        if not isinstance(self.source_fingerprint, str) or not self.source_fingerprint.strip():
            raise ValueError("source_fingerprint must be a non-empty string")
        if not torch.is_tensor(self.image):
            raise TypeError("identity source image must be a tensor")


class _ProgressState:
    def __init__(self, total: int, clock: Callable[[], float]) -> None:
        self.total = total
        self.clock = clock
        self.started_at = clock()
        self.current = 0
        self.cache_hits = 0

    def advance(self, *, cache_hit: bool) -> None:
        self.current += 1
        self.cache_hits += int(cache_hit)

    def snapshot(self) -> dict:
        elapsed = max(0.0, self.clock() - self.started_at)
        rate = self.current / elapsed if elapsed > 0 else 0.0
        eta = (self.total - self.current) / rate if rate > 0 else 0.0
        hit_rate = self.cache_hits / self.current if self.current > 0 else 0.0
        return {
            "current": self.current,
            "total": self.total,
            "rate": rate,
            "eta_seconds": max(0.0, eta),
            "cache_hit_rate": hit_rate,
        }


class IdentityAnchor:
    def __init__(
        self,
        *,
        cache: AtomicTensorCache,
        teacher: Sapiens2PretrainTeacher,
        feature_layer: str = "last_hidden_state",
        accelerator=None,
        heartbeat_callback: Callable[[dict], None] | None = None,
        heartbeat_interval: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not isinstance(feature_layer, str) or not feature_layer.strip():
            raise ValueError("feature_layer must be a non-empty string")
        self.cache = cache
        self.teacher = teacher
        self.feature_layer = feature_layer
        self.accelerator = accelerator
        self.heartbeat_callback = heartbeat_callback
        self.heartbeat_interval = heartbeat_interval
        self.clock = clock

    def cache_key(self, request: IdentityTargetRequest) -> AuxiliaryCacheKey:
        transform = dict(request.transform)
        transform["teacher_preprocess"] = self.teacher.preprocess_spec.cache_identity()
        return AuxiliaryCacheKey(
            source_fingerprint=request.source_fingerprint,
            transform=transform,
            teacher_repo=self.teacher.asset.repo_id,
            teacher_revision=self.teacher.asset.revision,
            feature_layer=self.feature_layer,
            schema_version=IDENTITY_CACHE_SCHEMA_VERSION,
        )

    def _is_main_process(self) -> bool:
        return self.accelerator is None or bool(getattr(self.accelerator, "is_main_process", True))

    def _barrier(self) -> None:
        if self.accelerator is not None:
            wait = getattr(self.accelerator, "wait_for_everyone", None)
            if not callable(wait):
                raise TypeError("identity target accelerator must provide wait_for_everyone()")
            wait()

    def _extract_target(self, request: IdentityTargetRequest) -> torch.Tensor:
        with torch.no_grad():
            target = self.teacher.features(request.image)
        if not torch.is_tensor(target):
            raise TypeError("Sapiens2 identity teacher must return a tensor target")
        return target.detach().to(device="cpu").requires_grad_(False)

    def prepare_targets(
        self,
        requests: Sequence[IdentityTargetRequest],
    ) -> dict[str, torch.Tensor]:
        prepared_requests = tuple(requests)
        progress = _ProgressState(len(prepared_requests), self.clock)
        heartbeat = ProgressHeartbeat(
            "sapiens2_identity_precompute",
            self.heartbeat_callback,
            interval=self.heartbeat_interval,
            clock=self.clock,
            payload_factory=progress.snapshot,
        )
        keys = [(request, self.cache_key(request)) for request in prepared_requests]
        targets: dict[str, torch.Tensor] = {}

        with heartbeat:
            if self._is_main_process():
                for request, key in keys:
                    cached = self.cache.read(key)
                    cache_hit = cached is not None
                    if cached is None:
                        cached = self._extract_target(request)
                        self.cache.write(key, cached)
                    progress.advance(cache_hit=cache_hit)
            self._barrier()

            for _, key in keys:
                target = self.cache.read(key)
                if target is None:
                    raise RuntimeError(
                        "missing cached identity target after rank-zero production and distributed barrier"
                    )
                targets[key.digest] = target.detach().requires_grad_(False)
                if not self._is_main_process():
                    progress.advance(cache_hit=True)

        return targets

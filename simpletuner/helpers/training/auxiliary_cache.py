"""Content-addressed atomic tensor caches for auxiliary training targets."""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
import uuid
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Callable, Mapping

import torch
from safetensors import safe_open
from safetensors.torch import save_file


class CacheCorruptionError(RuntimeError):
    """Raised when a cache entry cannot prove its identity and integrity."""


@dataclass(frozen=True, slots=True)
class AuxiliaryCacheKey:
    source_fingerprint: str
    transform: Mapping
    teacher_repo: str
    teacher_revision: str
    feature_layer: str
    schema_version: int = 1
    _payload_json: str = field(init=False, repr=False)
    _digest: str = field(init=False, repr=False)

    def __post_init__(self) -> None:
        for name in ("source_fingerprint", "teacher_repo", "teacher_revision", "feature_layer"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        if isinstance(self.schema_version, bool) or not isinstance(self.schema_version, int) or self.schema_version <= 0:
            raise ValueError("schema_version must be a positive integer")
        try:
            normalized_transform = json.loads(
                json.dumps(self.transform, sort_keys=True, separators=(",", ":"), allow_nan=False)
            )
            payload = {
                "feature_layer": self.feature_layer,
                "schema_version": self.schema_version,
                "source_fingerprint": self.source_fingerprint,
                "teacher_repo": self.teacher_repo,
                "teacher_revision": self.teacher_revision,
                "transform": normalized_transform,
            }
            payload_json = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ValueError("auxiliary cache identity must contain only finite JSON values") from exc
        object.__setattr__(self, "transform", MappingProxyType(normalized_transform))
        object.__setattr__(self, "_payload_json", payload_json)
        object.__setattr__(self, "_digest", hashlib.sha256(payload_json.encode("utf-8")).hexdigest())

    @property
    def payload(self) -> dict:
        return json.loads(self._payload_json)

    @property
    def canonical_json(self) -> str:
        return self._payload_json

    @property
    def digest(self) -> str:
        return self._digest


def _tensor_checksum(tensor: torch.Tensor) -> str:
    byte_view = tensor.detach().cpu().contiguous().view(torch.uint8)
    return hashlib.sha256(byte_view.numpy().tobytes()).hexdigest()


def _read_safetensor(path: Path) -> tuple[torch.Tensor, dict[str, str]]:
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        metadata = handle.metadata() or {}
        if "target" not in handle.keys():
            raise CacheCorruptionError("cache entry does not contain a target tensor")
        target = handle.get_tensor("target")
    return target, metadata


class AtomicTensorCache:
    def __init__(
        self,
        root: Path | str,
        *,
        tensor_writer: Callable = save_file,
        tensor_reader: Callable = _read_safetensor,
        replacer: Callable = os.replace,
    ) -> None:
        self.root = Path(root).expanduser()
        self.tensor_writer = tensor_writer
        self.tensor_reader = tensor_reader
        self.replacer = replacer

    def path_for(self, key: AuxiliaryCacheKey) -> Path:
        return self.root / key.digest[:2] / f"{key.digest}.safetensors"

    def write(self, key: AuxiliaryCacheKey, target: torch.Tensor) -> Path:
        if not torch.is_tensor(target):
            raise TypeError("auxiliary cache targets must be tensors")
        stored = target.detach().to(device="cpu").contiguous().clone()
        stored.requires_grad_(False)
        destination = self.path_for(key)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(
            f".{destination.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
        )
        metadata = {
            "cache_identity": key.canonical_json,
            "checksum": _tensor_checksum(stored),
            "dtype": str(stored.dtype),
            "shape": json.dumps(list(stored.shape), separators=(",", ":")),
        }
        try:
            self.tensor_writer({"target": stored}, str(temporary), metadata=metadata)
            os.chmod(temporary, 0o600)
            self.replacer(temporary, destination)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
        return destination

    def read(self, key: AuxiliaryCacheKey) -> torch.Tensor | None:
        path = self.path_for(key)
        if not path.is_file():
            return None
        try:
            target, metadata = self.tensor_reader(path)
        except CacheCorruptionError:
            raise
        except Exception as exc:
            raise CacheCorruptionError("tensor cache entry could not be decoded") from exc
        if metadata.get("cache_identity") != key.canonical_json:
            raise CacheCorruptionError("tensor cache identity does not match its key")
        if metadata.get("dtype") != str(target.dtype):
            raise CacheCorruptionError("tensor cache dtype metadata does not match its payload")
        if metadata.get("shape") != json.dumps(list(target.shape), separators=(",", ":")):
            raise CacheCorruptionError("tensor cache shape metadata does not match its payload")
        if metadata.get("checksum") != _tensor_checksum(target):
            raise CacheCorruptionError("tensor cache checksum does not match its payload")
        return target.detach().requires_grad_(False)

    def read_for_rebuild(self, key: AuxiliaryCacheKey) -> tuple[torch.Tensor | None, bool]:
        """Read an entry while allowing rank zero to atomically replace proven corruption."""

        try:
            return self.read(key), False
        except CacheCorruptionError:
            return None, True


class ProgressHeartbeat(AbstractContextManager):
    """Emit progress snapshots throughout a potentially blocking operation."""

    def __init__(
        self,
        operation: str,
        callback: Callable[[dict], None] | None,
        *,
        interval: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
        payload_factory: Callable[[], Mapping] | None = None,
    ) -> None:
        if not isinstance(operation, str) or not operation.strip():
            raise ValueError("heartbeat operation must be a non-empty string")
        if interval <= 0:
            raise ValueError("heartbeat interval must be positive")
        self.operation = operation
        self.callback = callback
        self.interval = float(interval)
        self.clock = clock
        self.payload_factory = payload_factory
        self._started_at = 0.0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _emit(self) -> None:
        if self.callback is None:
            return
        payload = dict(self.payload_factory() if self.payload_factory is not None else {})
        payload["operation"] = self.operation
        payload["elapsed_seconds"] = max(0.0, self.clock() - self._started_at)
        self.callback(payload)

    def _run(self) -> None:
        while not self._stop.wait(self.interval):
            self._emit()

    def __enter__(self):
        self._started_at = self.clock()
        self._emit()
        if self.callback is not None:
            self._thread = threading.Thread(
                target=self._run,
                name=f"{self.operation}-heartbeat",
                daemon=True,
            )
            self._thread.start()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=max(1.0, self.interval * 2))
        self._emit()
        return False

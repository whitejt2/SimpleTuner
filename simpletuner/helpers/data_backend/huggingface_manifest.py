"""Deterministic, bounded manifests for Hugging Face iterable datasets."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import time
import uuid
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional

from PIL import Image


STREAMING_MANIFEST_SCHEMA_VERSION = 1
DEFAULT_STREAMING_SHUFFLE_BUFFER_SIZE = 1000
logger = logging.getLogger("HuggingfaceStreamingManifest")


class StreamingManifestError(RuntimeError):
    """Base error for bounded streaming manifests."""


class StreamingManifestCorruptionError(StreamingManifestError):
    """Raised when a manifest cannot be safely decoded or verified."""


class StreamingManifestLockError(StreamingManifestError):
    """Raised when another process owns the manifest build lock."""


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _sha256(value: Any) -> str:
    if isinstance(value, bytes):
        payload = value
    else:
        payload = _canonical_json(value).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True, slots=True)
class StreamingManifestSpec:
    dataset_name: str
    dataset_config_name: Optional[str]
    split: str
    revision: Optional[str]
    seed: int
    sample_limit: Optional[int]
    time_limit_seconds: Optional[float]
    image_column: str = "image"
    caption_columns: tuple[str, ...] = ("text", "caption", "prompt")
    shuffle_buffer_size: int = DEFAULT_STREAMING_SHUFFLE_BUFFER_SIZE

    def __post_init__(self) -> None:
        if not isinstance(self.dataset_name, str) or not self.dataset_name.strip():
            raise ValueError("dataset_name must be a non-empty string")
        if self.dataset_config_name is not None and (
            not isinstance(self.dataset_config_name, str) or not self.dataset_config_name.strip()
        ):
            raise ValueError("dataset_config_name must be a non-empty string when provided")
        if not isinstance(self.split, str) or not self.split.strip():
            raise ValueError("split must be a non-empty string")
        if self.revision is not None and (not isinstance(self.revision, str) or not self.revision.strip()):
            raise ValueError("revision must be a non-empty string when provided")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("seed must be a non-negative integer")
        if self.sample_limit is not None and (
            isinstance(self.sample_limit, bool) or not isinstance(self.sample_limit, int) or self.sample_limit <= 0
        ):
            raise ValueError("sample_limit must be a positive integer when provided")
        if self.time_limit_seconds is not None and (
            isinstance(self.time_limit_seconds, bool)
            or not isinstance(self.time_limit_seconds, (int, float))
            or self.time_limit_seconds <= 0
        ):
            raise ValueError("time_limit_seconds must be a positive number when provided")
        if not isinstance(self.shuffle_buffer_size, int) or self.shuffle_buffer_size <= 0:
            raise ValueError("shuffle_buffer_size must be a positive integer")
        object.__setattr__(self, "caption_columns", tuple(self.caption_columns))

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["caption_columns"] = list(self.caption_columns)
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "StreamingManifestSpec":
        values = dict(payload)
        values["caption_columns"] = tuple(values.get("caption_columns", ()))
        return cls(**values)

    def spec_fingerprint(self) -> str:
        return _sha256(self.to_dict())


@dataclass(frozen=True, slots=True)
class StreamingManifestEntry:
    entry_id: str
    row_key: str
    duplicate_ordinal: int
    source_row_index: int
    width: int
    height: int
    caption_present: bool
    row_fingerprint: str

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "StreamingManifestEntry":
        return cls(
            entry_id=str(payload["entry_id"]),
            row_key=str(payload["row_key"]),
            duplicate_ordinal=int(payload["duplicate_ordinal"]),
            source_row_index=int(payload["source_row_index"]),
            width=int(payload["width"]),
            height=int(payload["height"]),
            caption_present=bool(payload["caption_present"]),
            row_fingerprint=str(payload["row_fingerprint"]),
        )


@dataclass(frozen=True, slots=True)
class StreamingManifest:
    spec: StreamingManifestSpec
    entries: tuple[StreamingManifestEntry, ...]
    stop_reason: str
    consumed_rows: int
    skipped_rows: int
    complete: bool = True
    created_at: str = ""
    schema_version: int = STREAMING_MANIFEST_SCHEMA_VERSION
    manifest_checksum: str = ""

    @property
    def spec_fingerprint(self) -> str:
        return self.spec.spec_fingerprint()

    def _payload_without_checksum(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "created_at": self.created_at,
            "complete": self.complete,
            "stop_reason": self.stop_reason,
            "consumed_rows": self.consumed_rows,
            "skipped_rows": self.skipped_rows,
            "spec_fingerprint": self.spec_fingerprint,
            "spec": self.spec.to_dict(),
            "entries": [asdict(entry) for entry in self.entries],
        }

    def calculated_checksum(self) -> str:
        return _sha256(self._payload_without_checksum())

    def validate_structure(self) -> None:
        if self.stop_reason not in {"sample_limit", "time_limit", "source_exhausted"}:
            raise StreamingManifestCorruptionError("streaming manifest has an invalid stop reason")
        if self.consumed_rows < 0 or self.skipped_rows < 0 or len(self.entries) > self.consumed_rows:
            raise StreamingManifestCorruptionError("streaming manifest row counts are invalid")
        entry_ids = [entry.entry_id for entry in self.entries]
        if len(entry_ids) != len(set(entry_ids)):
            raise StreamingManifestCorruptionError("streaming manifest contains a duplicate entry id")
        source_indices = [entry.source_row_index for entry in self.entries]
        if source_indices != sorted(source_indices) or len(source_indices) != len(set(source_indices)):
            raise StreamingManifestCorruptionError("streaming manifest source row indices are invalid")
        for entry in self.entries:
            dimensions_are_known = entry.width > 0 and entry.height > 0
            dimensions_are_deferred = entry.width == 0 and entry.height == 0
            if (
                entry.source_row_index < 0
                or entry.duplicate_ordinal < 0
                or not (dimensions_are_known or dimensions_are_deferred)
            ):
                raise StreamingManifestCorruptionError("streaming manifest entry metadata is invalid")
            for value in (entry.entry_id, entry.row_key, entry.row_fingerprint):
                if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
                    raise StreamingManifestCorruptionError("streaming manifest entry hash is invalid")

    def with_checksum(self) -> "StreamingManifest":
        return replace(self, manifest_checksum=self.calculated_checksum())

    def to_dict(self) -> dict[str, Any]:
        manifest = self if self.manifest_checksum else self.with_checksum()
        payload = manifest._payload_without_checksum()
        payload["manifest_checksum"] = manifest.manifest_checksum
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "StreamingManifest":
        if payload.get("schema_version") != STREAMING_MANIFEST_SCHEMA_VERSION:
            raise StreamingManifestCorruptionError(
                f"unsupported streaming manifest schema: {payload.get('schema_version')!r}"
            )
        try:
            manifest = cls(
                schema_version=int(payload["schema_version"]),
                created_at=str(payload["created_at"]),
                complete=bool(payload["complete"]),
                stop_reason=str(payload["stop_reason"]),
                consumed_rows=int(payload["consumed_rows"]),
                skipped_rows=int(payload["skipped_rows"]),
                spec=StreamingManifestSpec.from_dict(payload["spec"]),
                entries=tuple(StreamingManifestEntry.from_dict(entry) for entry in payload["entries"]),
                manifest_checksum=str(payload["manifest_checksum"]),
            )
        except StreamingManifestCorruptionError:
            raise
        except Exception as exc:
            raise StreamingManifestCorruptionError("streaming manifest is missing required fields") from exc

        if payload.get("spec_fingerprint") != manifest.spec_fingerprint:
            raise StreamingManifestCorruptionError("streaming manifest spec fingerprint is invalid")
        if not manifest.complete:
            raise StreamingManifestCorruptionError("streaming manifest is incomplete")
        if manifest.manifest_checksum != manifest.calculated_checksum():
            raise StreamingManifestCorruptionError("streaming manifest checksum is invalid")
        manifest.validate_structure()
        return manifest

    @classmethod
    def load(cls, path: str | Path) -> "StreamingManifest":
        source = Path(path)
        try:
            payload = json.loads(source.read_text(encoding="utf-8"))
        except FileNotFoundError:
            raise
        except Exception as exc:
            raise StreamingManifestCorruptionError("streaming manifest is not valid JSON") from exc
        if not isinstance(payload, Mapping):
            raise StreamingManifestCorruptionError("streaming manifest root must be an object")
        return cls.from_dict(payload)

    def write_atomic(self, path: str | Path) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.parent / f".{destination.name}.{uuid.uuid4().hex}.tmp"
        payload = _canonical_json(self.to_dict()) + "\n"
        try:
            descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            try:
                with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                    handle.write(payload)
                    handle.flush()
                    os.fsync(handle.fileno())
            except Exception:
                try:
                    os.close(descriptor)
                except OSError:
                    pass
                raise
            os.replace(temporary, destination)
            os.chmod(destination, 0o600)
        finally:
            temporary.unlink(missing_ok=True)


class _ManifestBuildLock:
    def __init__(self, destination: Path) -> None:
        self.path = destination.with_suffix(destination.suffix + ".lock")
        self._acquired = False

    def __enter__(self) -> "_ManifestBuildLock":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            descriptor = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError as exc:
            raise StreamingManifestLockError(f"streaming manifest build lock is already held: {self.path.name}") from exc
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(str(os.getpid()))
        self._acquired = True
        return self

    def __exit__(self, exc_type, exc, traceback) -> bool:
        del exc_type, exc, traceback
        if self._acquired:
            self.path.unlink(missing_ok=True)
        return False


class StreamingManifestBuilder:
    def __init__(
        self,
        spec: StreamingManifestSpec,
        dataset_factory: Callable[[StreamingManifestSpec], Iterable[Mapping[str, Any]]],
        *,
        clock: Callable[[], float] = time.monotonic,
        heartbeat: Optional[Callable[[dict[str, Any]], None]] = None,
        heartbeat_interval_seconds: float = 30.0,
        row_filter: Optional[Callable[[Mapping[str, Any]], bool]] = None,
        accelerator: Any = None,
    ) -> None:
        self.spec = spec
        self.dataset_factory = dataset_factory
        self.clock = clock
        self.heartbeat = heartbeat
        self._heartbeat_failed = False
        if heartbeat_interval_seconds <= 0:
            raise ValueError("heartbeat_interval_seconds must be positive")
        self.heartbeat_interval_seconds = float(heartbeat_interval_seconds)
        self.row_filter = row_filter
        self.accelerator = accelerator

    @staticmethod
    def _safe_value(value: Any) -> Any:
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        if isinstance(value, bytes):
            return {"bytes_sha256": _sha256(value)}
        if isinstance(value, Mapping):
            return {
                str(key): StreamingManifestBuilder._safe_value(item)
                for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
                if str(key).lower() not in {"token", "hf_token", "access_token", "authorization"}
            }
        if isinstance(value, (list, tuple)):
            return [StreamingManifestBuilder._safe_value(item) for item in value]
        return {"type": f"{type(value).__module__}.{type(value).__qualname__}"}

    @classmethod
    def _row_key(cls, row: Mapping[str, Any], image: Any, image_fingerprint: Optional[str]) -> Optional[str]:
        for field_name in ("id", "__key__", "key", "filename"):
            value = row.get(field_name)
            if value not in (None, ""):
                return _sha256({"field": field_name, "value": cls._safe_value(value)})
        if isinstance(image, Mapping) and image.get("path") not in (None, ""):
            return _sha256({"field": "image.path", "value": cls._safe_value(image.get("path"))})
        if image_fingerprint is not None:
            return _sha256({"field": "image.content", "value": image_fingerprint})
        return None

    @staticmethod
    def _image_dimensions(image: Any, row: Mapping[str, Any]) -> Optional[tuple[int, int]]:
        width = row.get("width")
        height = row.get("height")
        if isinstance(width, int) and not isinstance(width, bool) and isinstance(height, int) and not isinstance(height, bool):
            if width > 0 and height > 0:
                return width, height

        if isinstance(image, Image.Image):
            return tuple(int(value) for value in image.size)
        if isinstance(image, Mapping):
            width = image.get("width")
            height = image.get("height")
            if isinstance(width, int) and isinstance(height, int) and width > 0 and height > 0:
                return width, height
            raw_bytes = image.get("bytes")
            path = image.get("path")
            try:
                if isinstance(raw_bytes, (bytes, bytearray, memoryview)):
                    with Image.open(BytesIO(bytes(raw_bytes))) as decoded:
                        return tuple(int(value) for value in decoded.size)
                if isinstance(path, (str, Path)):
                    with Image.open(path) as decoded:
                        return tuple(int(value) for value in decoded.size)
            except Exception:
                return None
        if isinstance(image, (bytes, bytearray, memoryview)):
            try:
                with Image.open(BytesIO(bytes(image))) as decoded:
                    return tuple(int(value) for value in decoded.size)
            except Exception:
                return None
        if isinstance(image, (str, Path)):
            try:
                with Image.open(image) as decoded:
                    return tuple(int(value) for value in decoded.size)
            except Exception:
                return None
        shape = getattr(image, "shape", None)
        if shape is not None and len(shape) >= 2:
            if len(shape) >= 3 and int(shape[-1]) in {1, 3, 4}:
                height, width = int(shape[-3]), int(shape[-2])
            elif len(shape) >= 3 and int(shape[-3]) in {1, 3, 4}:
                height, width = int(shape[-2]), int(shape[-1])
            else:
                height, width = int(shape[-2]), int(shape[-1])
            if width > 0 and height > 0:
                return width, height
        return None

    @staticmethod
    def _image_fingerprint(image: Any) -> Optional[str]:
        try:
            if isinstance(image, Image.Image):
                return _sha256(image.tobytes())
            if isinstance(image, Mapping):
                if isinstance(image.get("bytes"), (bytes, bytearray, memoryview)):
                    return _sha256(bytes(image["bytes"]))
                if isinstance(image.get("path"), (str, Path)):
                    digest = hashlib.sha256()
                    with open(image["path"], "rb") as handle:
                        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                            digest.update(chunk)
                    return digest.hexdigest()
            if isinstance(image, (bytes, bytearray, memoryview)):
                return _sha256(bytes(image))
            if isinstance(image, (str, Path)):
                digest = hashlib.sha256()
                with open(image, "rb") as handle:
                    for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                        digest.update(chunk)
                return digest.hexdigest()
            if hasattr(image, "tobytes"):
                return _sha256(image.tobytes())
            if hasattr(image, "detach") and hasattr(image, "cpu"):
                return _sha256(image.detach().cpu().contiguous().numpy().tobytes())
        except Exception:
            pass
        return None

    def _entry(
        self,
        row: Mapping[str, Any],
        source_row_index: int,
        duplicate_counts: dict[str, int],
    ) -> Optional[StreamingManifestEntry]:
        if not isinstance(row, Mapping):
            return None
        image = row.get(self.spec.image_column)
        if image is None:
            return None
        dimensions = self._image_dimensions(image, row)
        width, height = dimensions if dimensions is not None else (0, 0)
        image_fingerprint = self._image_fingerprint(image)
        row_key = self._row_key(row, image, image_fingerprint)
        if row_key is None:
            raise StreamingManifestError(
                "streaming source cannot provide a stable row identity; add an id/key/filename column or decodable image content"
            )
        duplicate_ordinal = duplicate_counts.get(row_key, 0)
        duplicate_counts[row_key] = duplicate_ordinal + 1
        caption_present = any(row.get(column) not in (None, "", [], ()) for column in self.spec.caption_columns)
        row_fingerprint = _sha256(
            {
                "row_key": row_key,
                "width": width,
                "height": height,
                "caption_present": caption_present,
                "image_fingerprint": image_fingerprint,
            }
        )
        entry_id = _sha256(
            {
                "spec": self.spec.spec_fingerprint(),
                "row_key": row_key,
                "duplicate_ordinal": duplicate_ordinal,
                "source_row_index": source_row_index,
            }
        )
        return StreamingManifestEntry(
            entry_id=entry_id,
            row_key=row_key,
            duplicate_ordinal=duplicate_ordinal,
            source_row_index=source_row_index,
            width=width,
            height=height,
            caption_present=caption_present,
            row_fingerprint=row_fingerprint,
        )

    def _emit(self, event: str, *, accepted: int, consumed: int, skipped: int, elapsed: float) -> None:
        if self.heartbeat is None:
            return
        try:
            self.heartbeat(
                {
                    "event": event,
                    "accepted": accepted,
                    "consumed": consumed,
                    "skipped": skipped,
                    "rate": accepted / elapsed if elapsed > 0 else 0.0,
                    "elapsed": elapsed,
                    "sample_limit": self.spec.sample_limit,
                    "time_limit_seconds": self.spec.time_limit_seconds,
                }
            )
        except Exception:
            if not self._heartbeat_failed:
                logger.warning("Streaming-manifest heartbeat delivery failed; bounded processing will continue.")
                self._heartbeat_failed = True

    def build_in_memory(self) -> StreamingManifest:
        if self.spec.sample_limit is None and self.spec.time_limit_seconds is None:
            raise ValueError("building a streaming manifest requires a finite sample or time bound")

        dataset = self.dataset_factory(self.spec)
        shuffle = getattr(dataset, "shuffle", None)
        if not callable(shuffle):
            raise ValueError("streaming dataset must support deterministic shuffle(seed, buffer_size)")
        dataset = shuffle(seed=self.spec.seed, buffer_size=self.spec.shuffle_buffer_size)
        iterator = iter(dataset)

        entries: list[StreamingManifestEntry] = []
        duplicate_counts: dict[str, int] = {}
        consumed = 0
        skipped = 0
        stop_reason = "source_exhausted"
        started = self.clock()
        last_heartbeat = started
        now = started

        watchdog_stop = threading.Event()
        progress_lock = threading.Lock()
        progress = {"accepted": 0, "consumed": 0, "skipped": 0}
        watchdog_started = time.monotonic()

        def watchdog() -> None:
            while not watchdog_stop.wait(self.heartbeat_interval_seconds):
                with progress_lock:
                    snapshot = dict(progress)
                try:
                    self._emit(
                        "progress",
                        accepted=snapshot["accepted"],
                        consumed=snapshot["consumed"],
                        skipped=snapshot["skipped"],
                        elapsed=max(0.0, time.monotonic() - watchdog_started),
                    )
                except Exception:
                    # Progress reporting must never strand the bounded build.
                    continue

        watchdog_thread = None
        if self.heartbeat is not None:
            watchdog_thread = threading.Thread(target=watchdog, name="hf-streaming-manifest-heartbeat", daemon=True)
            watchdog_thread.start()

        try:
            while True:
                now = self.clock()
                if self.spec.sample_limit is not None and len(entries) >= self.spec.sample_limit:
                    stop_reason = "sample_limit"
                    break
                if self.spec.time_limit_seconds is not None and now - started >= self.spec.time_limit_seconds:
                    stop_reason = "time_limit"
                    break
                if now - last_heartbeat >= 30.0:
                    self._emit(
                        "progress",
                        accepted=len(entries),
                        consumed=consumed,
                        skipped=skipped,
                        elapsed=max(0.0, now - started),
                    )
                    last_heartbeat = now
                try:
                    row = next(iterator)
                except StopIteration:
                    stop_reason = "source_exhausted"
                    break
                source_row_index = consumed
                consumed += 1
                if self.row_filter is not None and not self.row_filter(row):
                    skipped += 1
                    with progress_lock:
                        progress.update(accepted=len(entries), consumed=consumed, skipped=skipped)
                    continue
                entry = self._entry(row, source_row_index, duplicate_counts)
                if entry is None:
                    skipped += 1
                else:
                    entries.append(entry)
                with progress_lock:
                    progress.update(accepted=len(entries), consumed=consumed, skipped=skipped)
        finally:
            watchdog_stop.set()
            if watchdog_thread is not None:
                watchdog_thread.join(timeout=1.0)

        self._emit(
            "complete",
            accepted=len(entries),
            consumed=consumed,
            skipped=skipped,
            elapsed=max(0.0, now - started),
        )
        return StreamingManifest(
            spec=self.spec,
            entries=tuple(entries),
            stop_reason=stop_reason,
            consumed_rows=consumed,
            skipped_rows=skipped,
            complete=True,
            created_at=datetime.now(timezone.utc).isoformat(),
        ).with_checksum()

    def build(self, destination: str | Path) -> StreamingManifest:
        path = Path(destination)
        with _ManifestBuildLock(path):
            manifest = self.build_in_memory()
            manifest.write_atomic(path)
            return manifest

    def build_or_load(self, destination: str | Path, *, refresh: str) -> StreamingManifest:
        if refresh not in {"reuse", "if-stale", "always"}:
            raise ValueError("refresh must be one of: reuse, if-stale, always")
        path = Path(destination)
        existing = None
        if path.exists():
            existing = StreamingManifest.load(path)
            identity_matches = existing.spec_fingerprint == self.spec.spec_fingerprint()
            if refresh == "reuse":
                if not identity_matches:
                    raise ValueError("reusable streaming manifest does not match the requested dataset identity")
                return existing
            if refresh == "if-stale" and identity_matches:
                return existing
        elif refresh == "reuse":
            raise FileNotFoundError(f"reusable streaming manifest does not exist: {path.name}")
        return self.build(path)

    def build_distributed(self, destination: str | Path, *, refresh: str) -> StreamingManifest:
        if self.accelerator is None:
            return self.build_or_load(destination, refresh=refresh)

        path = Path(destination)
        error_path = path.with_suffix(path.suffix + ".error")
        is_main = bool(getattr(self.accelerator, "is_main_process", True))
        result = None
        error = None
        if is_main:
            error_path.unlink(missing_ok=True)
            try:
                result = self.build_or_load(path, refresh=refresh)
            except Exception as exc:
                error = exc
                error_path.parent.mkdir(parents=True, exist_ok=True)
                error_path.write_text(
                    _canonical_json({"error": "streaming manifest build failed on rank zero"}),
                    encoding="utf-8",
                )
                os.chmod(error_path, 0o600)

        self.accelerator.wait_for_everyone()
        if error is not None:
            raise error
        if error_path.exists():
            raise StreamingManifestError("streaming manifest build failed on rank zero")
        if result is not None:
            return result
        return StreamingManifest.load(path)

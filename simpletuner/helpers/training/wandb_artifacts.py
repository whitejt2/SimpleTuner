"""Bounded asynchronous checkpoint artifact uploads for Weights & Biases."""

from __future__ import annotations

import hashlib
import json
import logging
import queue
import re
import tempfile
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Optional

from simpletuner.helpers.training.artifact_redaction import redact_text
from simpletuner.helpers.utils.checkpoint_manager import CHECKPOINT_GUARD_FILENAME, CHECKPOINT_MANIFEST_FILENAME


logger = logging.getLogger(__name__)

UPLOAD_JOURNAL_VERSION = 1
UPLOAD_MANIFEST_VERSION = 1
_STOP = object()


class IncompleteCheckpointError(ValueError):
    pass


class ArtifactUploadError(RuntimeError):
    pass


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_sha256(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ).hexdigest()


def _checkpoint_step(root: Path) -> int:
    state_path = root / "training_state.json"
    try:
        payload = json.loads(state_path.read_text(encoding="utf-8"))
        value = payload.get("global_step")
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            return value
    except Exception:
        pass
    match = re.fullmatch(r"checkpoint-(\d+)(?:-[A-Za-z0-9_.-]+)?", root.name)
    if match:
        return int(match.group(1))
    raise IncompleteCheckpointError("checkpoint step cannot be determined")


def _validate_completed_checkpoint(path: str | Path) -> Path:
    root = Path(path).expanduser().resolve()
    if root.name.endswith("-tmp"):
        raise IncompleteCheckpointError("temporary checkpoint directories cannot be uploaded")
    if not root.is_dir():
        raise IncompleteCheckpointError("checkpoint directory does not exist")
    if not (root / CHECKPOINT_GUARD_FILENAME).is_file():
        raise IncompleteCheckpointError("checkpoint completion guard is missing")
    manifest_path = root / CHECKPOINT_MANIFEST_FILENAME
    if not manifest_path.is_file():
        raise IncompleteCheckpointError("checkpoint manifest is missing")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as error:
        raise IncompleteCheckpointError("checkpoint manifest is unreadable") from error
    if not isinstance(manifest, dict) or not isinstance(manifest.get("files"), list):
        raise IncompleteCheckpointError("checkpoint manifest is invalid")
    return root


@dataclass(frozen=True, slots=True)
class CheckpointFile:
    relative_path: str
    size: int
    sha256: str


@dataclass(frozen=True, slots=True)
class CheckpointSnapshot:
    checkpoint_path: str
    checkpoint_name: str
    step: int
    files: tuple[CheckpointFile, ...]
    checkpoint_manifest_checksum: str
    snapshot_checksum: str

    @classmethod
    def capture(cls, path: str | Path, *, step: Optional[int] = None) -> "CheckpointSnapshot":
        root = _validate_completed_checkpoint(path)
        entries = []
        for file_path in sorted(root.rglob("*")):
            if not file_path.is_file() or file_path.name in {CHECKPOINT_GUARD_FILENAME, f"{CHECKPOINT_GUARD_FILENAME}.tmp"}:
                continue
            entries.append(
                CheckpointFile(
                    relative_path=file_path.relative_to(root).as_posix(),
                    size=file_path.stat().st_size,
                    sha256=_sha256_file(file_path),
                )
            )
        if not entries:
            raise IncompleteCheckpointError("checkpoint has no uploadable files")
        manifest_checksum = _sha256_file(root / CHECKPOINT_MANIFEST_FILENAME)
        resolved_step = _checkpoint_step(root) if step is None else int(step)
        payload = {
            "checkpoint_name": root.name,
            "step": resolved_step,
            "checkpoint_manifest_checksum": manifest_checksum,
            "files": [asdict(entry) for entry in entries],
        }
        return cls(
            checkpoint_path=str(root),
            checkpoint_name=root.name,
            step=resolved_step,
            files=tuple(entries),
            checkpoint_manifest_checksum=manifest_checksum,
            snapshot_checksum=_canonical_sha256(payload),
        )

    def verify(self) -> bool:
        try:
            root = _validate_completed_checkpoint(self.checkpoint_path)
            if _sha256_file(root / CHECKPOINT_MANIFEST_FILENAME) != self.checkpoint_manifest_checksum:
                return False
            current_files = {
                path.relative_to(root).as_posix(): path
                for path in root.rglob("*")
                if path.is_file() and path.name not in {CHECKPOINT_GUARD_FILENAME, f"{CHECKPOINT_GUARD_FILENAME}.tmp"}
            }
            if set(current_files) != {entry.relative_path for entry in self.files}:
                return False
            return all(
                current_files[entry.relative_path].stat().st_size == entry.size
                and _sha256_file(current_files[entry.relative_path]) == entry.sha256
                for entry in self.files
            )
        except Exception:
            return False

    def to_manifest(self) -> dict[str, Any]:
        return {
            "version": UPLOAD_MANIFEST_VERSION,
            "checkpoint": self.checkpoint_name,
            "step": self.step,
            "checkpoint_manifest_checksum": self.checkpoint_manifest_checksum,
            "snapshot_checksum": self.snapshot_checksum,
            "files": [asdict(entry) for entry in self.files],
        }


@dataclass(frozen=True, slots=True)
class CommittedArtifactReceipt:
    """Remote commit evidence bound to one immutable checkpoint snapshot."""

    state: str
    snapshot_checksum: str
    artifact_name: Optional[str] = None
    version: Optional[str] = None
    digest: Optional[str] = None
    commit_hash: Optional[str] = None

    @property
    def committed(self) -> bool:
        return str(self.state).upper() == "COMMITTED"


@dataclass(frozen=True, slots=True)
class CheckpointRetirementResult:
    snapshot_checksum: str
    checkpoint_path: str
    status: str
    reason: str


class VerifiedCheckpointRetirement:
    """Retire only remotely committed, locally unchanged, unreferenced checkpoints."""

    def __init__(
        self,
        *,
        checkpoint_root: str | Path,
        minimum_local_checkpoints: int,
        remove_checkpoint: Callable[[Path], None],
        enabled: bool = False,
        active_resume_checkpoint: Optional[Callable[[], Optional[str]]] = None,
        has_outstanding_readers: Optional[Callable[[Path], bool]] = None,
    ) -> None:
        if (
            isinstance(minimum_local_checkpoints, bool)
            or not isinstance(minimum_local_checkpoints, int)
            or minimum_local_checkpoints < 0
        ):
            raise ValueError("minimum_local_checkpoints must be a non-negative integer")
        if not callable(remove_checkpoint):
            raise TypeError("remove_checkpoint must be callable")
        self.enabled = bool(enabled)
        self.checkpoint_root = Path(checkpoint_root).expanduser().resolve()
        self.minimum_local_checkpoints = minimum_local_checkpoints
        self.remove_checkpoint = remove_checkpoint
        self.active_resume_checkpoint = active_resume_checkpoint or (lambda: None)
        self.has_outstanding_readers = has_outstanding_readers or (lambda _path: False)
        self._candidates: dict[str, tuple[CheckpointSnapshot, CommittedArtifactReceipt]] = {}

    @staticmethod
    def _result(snapshot: CheckpointSnapshot, status: str, reason: str) -> CheckpointRetirementResult:
        return CheckpointRetirementResult(
            snapshot_checksum=snapshot.snapshot_checksum,
            checkpoint_path=snapshot.checkpoint_path,
            status=status,
            reason=reason,
        )

    def consider(
        self,
        snapshot: CheckpointSnapshot,
        receipt: Any,
    ) -> tuple[CheckpointRetirementResult, ...]:
        if not self.enabled:
            return (self._result(snapshot, "retained", "verified checkpoint retirement is disabled"),)
        if not isinstance(receipt, CommittedArtifactReceipt) or not receipt.committed:
            return (self._result(snapshot, "retained", "remote artifact is not committed"),)
        if receipt.snapshot_checksum != snapshot.snapshot_checksum:
            return (self._result(snapshot, "retained", "remote artifact snapshot checksum does not match"),)
        if not snapshot.verify():
            return (self._result(snapshot, "retained", "checkpoint changed after remote artifact commit"),)
        self._candidates[snapshot.snapshot_checksum] = (snapshot, receipt)
        return self.sweep()

    def _completed_checkpoints(self) -> list[Path]:
        if not self.checkpoint_root.is_dir():
            return []
        completed = []
        for path in self.checkpoint_root.iterdir():
            if not path.is_dir() or re.fullmatch(r"checkpoint-\d+", path.name) is None:
                continue
            if (path / CHECKPOINT_GUARD_FILENAME).is_file() and (path / CHECKPOINT_MANIFEST_FILENAME).is_file():
                completed.append(path.resolve())
        return sorted(completed, key=lambda path: int(path.name.split("-", 1)[1]))

    def _active_resume_path(self) -> tuple[Optional[Path], Optional[str]]:
        try:
            value = self.active_resume_checkpoint()
        except Exception:
            return None, "active resume checkpoint could not be determined"
        if value in (None, "", "None"):
            return None, None
        if str(value).lower() == "latest":
            return None, "active resume checkpoint is unresolved"
        path = Path(str(value)).expanduser()
        if not path.is_absolute():
            path = self.checkpoint_root / path
        return path.resolve(), None

    def sweep(self) -> tuple[CheckpointRetirementResult, ...]:
        if not self.enabled:
            return ()
        completed = self._completed_checkpoints()
        protected = set(completed[-self.minimum_local_checkpoints :]) if self.minimum_local_checkpoints else set()
        active_resume, resume_error = self._active_resume_path()
        results = []
        for checksum, (snapshot, receipt) in sorted(
            tuple(self._candidates.items()), key=lambda item: item[1][0].step
        ):
            path = Path(snapshot.checkpoint_path).resolve()
            if path.parent != self.checkpoint_root or re.fullmatch(r"checkpoint-\d+", path.name) is None:
                results.append(self._result(snapshot, "retained", "checkpoint is outside the managed root"))
                continue
            if path not in completed or not path.exists():
                self._candidates.pop(checksum, None)
                results.append(self._result(snapshot, "retired", "checkpoint is already absent"))
                continue
            if path in protected or len(completed) <= self.minimum_local_checkpoints:
                results.append(self._result(snapshot, "retained", "minimum local checkpoint retention"))
                continue
            if resume_error is not None:
                results.append(self._result(snapshot, "retained", resume_error))
                continue
            if active_resume is not None and path == active_resume:
                results.append(self._result(snapshot, "retained", "checkpoint is active for resume"))
                continue
            try:
                has_readers = bool(self.has_outstanding_readers(path))
            except Exception:
                results.append(self._result(snapshot, "retained", "checkpoint readers could not be determined"))
                continue
            if has_readers:
                results.append(self._result(snapshot, "retained", "checkpoint has outstanding readers"))
                continue
            if not receipt.committed or receipt.snapshot_checksum != snapshot.snapshot_checksum:
                results.append(self._result(snapshot, "retained", "remote commit evidence no longer matches"))
                continue
            if not snapshot.verify():
                results.append(self._result(snapshot, "retained", "checkpoint changed after remote artifact commit"))
                continue
            try:
                self.remove_checkpoint(path)
            except Exception as error:
                results.append(
                    self._result(snapshot, "retained", f"checkpoint removal failed: {type(error).__name__}")
                )
                continue
            if path.exists():
                results.append(self._result(snapshot, "retained", "checkpoint removal did not complete"))
                continue
            self._candidates.pop(checksum, None)
            completed = [item for item in completed if item != path]
            results.append(self._result(snapshot, "retired", "verified remote artifact and retention policy"))
        return tuple(results)


@dataclass(frozen=True, slots=True)
class ArtifactUploadStatus:
    job_id: str
    checkpoint_path: str
    step: Optional[int]
    status: str
    attempts: int
    error: Optional[str]
    result: Any = None
    snapshot_checksum: Optional[str] = None
    retirement_status: Optional[str] = None
    retirement_reason: Optional[str] = None
    remote_committed: bool = False


@dataclass(slots=True)
class _UploadJob:
    job_id: str
    checkpoint_path: str
    step: Optional[int]
    status: str = "queued"
    attempts: int = 0
    error: Optional[str] = None
    result: Any = None
    snapshot_checksum: Optional[str] = None
    retirement_status: Optional[str] = None
    retirement_reason: Optional[str] = None
    remote_committed: bool = False

    def public(self) -> ArtifactUploadStatus:
        return ArtifactUploadStatus(
            job_id=self.job_id,
            checkpoint_path=self.checkpoint_path,
            step=self.step,
            status=self.status,
            attempts=self.attempts,
            error=self.error,
            result=self.result,
            snapshot_checksum=self.snapshot_checksum,
            retirement_status=self.retirement_status,
            retirement_reason=self.retirement_reason,
            remote_committed=self.remote_committed,
        )


class ArtifactUploadManager:
    """Rank-zero owner of a bounded checkpoint upload worker and journal."""

    def __init__(
        self,
        upload: Callable[[CheckpointSnapshot], Any],
        *,
        is_main_process: bool,
        queue_size: int = 2,
        retries: int = 2,
        retry_delay_seconds: float = 1.0,
        journal_path: str | Path | None = None,
        retirement_policy: Optional[VerifiedCheckpointRetirement] = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if isinstance(queue_size, bool) or not isinstance(queue_size, int) or queue_size <= 0:
            raise ValueError("artifact queue_size must be a positive integer")
        if isinstance(retries, bool) or not isinstance(retries, int) or retries < 0:
            raise ValueError("artifact retries must be a non-negative integer")
        if retry_delay_seconds < 0:
            raise ValueError("artifact retry delay must be non-negative")
        self.upload = upload
        self.is_main_process = bool(is_main_process)
        self.queue_size = queue_size
        self.retries = retries
        self.retry_delay_seconds = float(retry_delay_seconds)
        self.journal_path = Path(journal_path).expanduser() if journal_path else None
        self.retirement_policy = retirement_policy
        self._allow_retirement = retirement_policy is not None
        self.sleep = sleep
        self.last_error: Optional[str] = None
        self._jobs: dict[str, _UploadJob] = {}
        self._lock = threading.RLock()
        self._queue: queue.Queue[Any] = queue.Queue(maxsize=queue_size)
        self._accepting = self.is_main_process
        self._closed = False
        self._sentinel_enqueued = False
        self._worker: Optional[threading.Thread] = None

        resume_ids = self._load_journal() if self.is_main_process else []
        if self.is_main_process:
            self._worker = threading.Thread(
                target=self._worker_loop,
                name="wandb-checkpoint-artifacts",
                daemon=True,
            )
            self._worker.start()
            for job_id in resume_ids:
                self._queue.put(job_id)

    @property
    def status(self) -> str:
        if not self.is_main_process:
            return "non_owner"
        if self._closed:
            return "closed"
        if not self._accepting:
            return "closing"
        return "active"

    def _journal_payload(self) -> dict[str, Any]:
        return {
            "version": UPLOAD_JOURNAL_VERSION,
            "jobs": [
                {
                    "job_id": job.job_id,
                    "checkpoint_path": job.checkpoint_path,
                    "step": job.step,
                    "status": job.status,
                    "attempts": job.attempts,
                    "error": job.error,
                    "snapshot_checksum": job.snapshot_checksum,
                    "retirement_status": job.retirement_status,
                    "retirement_reason": job.retirement_reason,
                    "remote_committed": job.remote_committed,
                    "result": job.result if isinstance(job.result, (str, int, float, bool, type(None))) else repr(job.result),
                }
                for job in self._jobs.values()
            ],
        }

    def _persist_journal(self) -> None:
        if self.journal_path is None:
            return
        self.journal_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.journal_path.with_name(f".{self.journal_path.name}.tmp")
        temporary.write_text(json.dumps(self._journal_payload(), indent=2, sort_keys=True), encoding="utf-8")
        temporary.replace(self.journal_path)

    def _load_journal(self) -> list[str]:
        if self.journal_path is None or not self.journal_path.is_file():
            return []
        try:
            payload = json.loads(self.journal_path.read_text(encoding="utf-8"))
        except Exception as error:
            self.last_error = f"upload journal is unreadable: {redact_text(str(error))}"
            logger.error(self.last_error)
            return []
        if payload.get("version") != UPLOAD_JOURNAL_VERSION or not isinstance(payload.get("jobs"), list):
            self.last_error = "upload journal has an unsupported format"
            logger.error(self.last_error)
            return []
        resume_ids = []
        for item in payload["jobs"]:
            if not isinstance(item, dict) or not item.get("job_id") or not item.get("checkpoint_path"):
                continue
            status = str(item.get("status", "queued"))
            if status in {"queued", "uploading"}:
                status = "queued"
                resume_ids.append(str(item["job_id"]))
            self._jobs[str(item["job_id"])] = _UploadJob(
                job_id=str(item["job_id"]),
                checkpoint_path=str(item["checkpoint_path"]),
                step=item.get("step"),
                status=status,
                attempts=int(item.get("attempts", 0) or 0),
                error=item.get("error"),
                result=item.get("result"),
                snapshot_checksum=item.get("snapshot_checksum"),
                retirement_status=item.get("retirement_status"),
                retirement_reason=item.get("retirement_reason"),
                remote_committed=bool(item.get("remote_committed", False)),
            )
        return resume_ids

    def _apply_retirement_results(self, results: tuple[CheckpointRetirementResult, ...]) -> None:
        if not results:
            return
        with self._lock:
            by_checksum = {
                job.snapshot_checksum: job for job in self._jobs.values() if job.snapshot_checksum is not None
            }
            for result in results:
                job = by_checksum.get(result.snapshot_checksum)
                if job is not None:
                    job.retirement_status = result.status
                    job.retirement_reason = result.reason
            self._persist_journal()

    def submit(self, checkpoint_path: str | Path, *, step: Optional[int] = None) -> Optional[str]:
        if not self.is_main_process or not self._accepting:
            return None
        try:
            root = _validate_completed_checkpoint(checkpoint_path)
        except Exception as error:
            self.last_error = redact_text(str(error))
            raise
        identity = _canonical_sha256(
            {
                "path": str(root),
                "manifest_checksum": _sha256_file(root / CHECKPOINT_MANIFEST_FILENAME),
            }
        )
        job_id = f"{root.name}-{identity[:16]}"
        with self._lock:
            existing = self._jobs.get(job_id)
            if existing is not None:
                return job_id
            job = _UploadJob(job_id=job_id, checkpoint_path=str(root), step=step)
            try:
                self._queue.put_nowait(job_id)
            except queue.Full:
                self.last_error = "checkpoint artifact queue is full"
                logger.error(self.last_error)
                return None
            self._jobs[job_id] = job
            self._persist_journal()
        return job_id

    def _worker_loop(self) -> None:
        while True:
            item = self._queue.get()
            try:
                if item is _STOP:
                    return
                with self._lock:
                    job = self._jobs.get(str(item))
                    if job is None or job.status == "cancelled":
                        continue
                    job.status = "uploading"
                    job.error = None
                    self._persist_journal()
                try:
                    snapshot = CheckpointSnapshot.capture(job.checkpoint_path, step=job.step)
                except Exception as error:
                    with self._lock:
                        job.status = "failed"
                        job.error = redact_text(str(error))
                        self.last_error = job.error
                        self._persist_journal()
                    continue
                with self._lock:
                    job.snapshot_checksum = snapshot.snapshot_checksum
                    self._persist_journal()
                for attempt in range(self.retries + 1):
                    with self._lock:
                        job.attempts += 1
                        self._persist_journal()
                    try:
                        result = self.upload(snapshot)
                    except Exception as error:
                        safe_error = redact_text(str(error))
                        with self._lock:
                            job.error = safe_error
                            self.last_error = safe_error
                            self._persist_journal()
                        if attempt < self.retries:
                            self.sleep(self.retry_delay_seconds * (2**attempt))
                            continue
                        with self._lock:
                            job.status = "failed"
                            self._persist_journal()
                        logger.error("W&B checkpoint artifact upload failed: %s", safe_error)
                        break
                    with self._lock:
                        job.status = "succeeded"
                        job.error = None
                        job.result = result
                        job.remote_committed = isinstance(result, CommittedArtifactReceipt) and result.committed
                        self._persist_journal()
                    with self._lock:
                        retirement_allowed = self._allow_retirement
                    if self.retirement_policy is not None and retirement_allowed:
                        retirement_results = self.retirement_policy.consider(snapshot, result)
                        self._apply_retirement_results(retirement_results)
                    break
            finally:
                self._queue.task_done()

    def poll(self, job_id: Optional[str] = None, *, raise_errors: bool = True):
        with self._lock:
            if job_id is not None:
                if job_id not in self._jobs:
                    raise KeyError(f"unknown artifact upload job: {job_id}")
                result = self._jobs[job_id].public()
                if raise_errors and result.status == "failed":
                    raise ArtifactUploadError(result.error or "checkpoint artifact upload failed")
                return result
            results = tuple(job.public() for job in self._jobs.values())
            if raise_errors:
                failed = next((result for result in results if result.status == "failed"), None)
                if failed is not None:
                    raise ArtifactUploadError(failed.error or "checkpoint artifact upload failed")
            return results

    def drain(self, *, timeout: Optional[float] = None, raise_errors: bool = True):
        if not self.is_main_process:
            return ()
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._queue.all_tasks_done:
            while self._queue.unfinished_tasks:
                if deadline is None:
                    self._queue.all_tasks_done.wait()
                    continue
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("timed out waiting for checkpoint artifact uploads")
                self._queue.all_tasks_done.wait(remaining)
        return self.poll(raise_errors=raise_errors)

    def close(
        self,
        *,
        drain: bool = True,
        timeout: Optional[float] = None,
        raise_errors: bool = True,
    ):
        if not self.is_main_process:
            return ()
        if not drain:
            with self._lock:
                self._allow_retirement = False
        self._accepting = False
        if not drain:
            while True:
                try:
                    item = self._queue.get_nowait()
                except queue.Empty:
                    break
                if item is _STOP:
                    self._sentinel_enqueued = False
                else:
                    with self._lock:
                        job = self._jobs.get(str(item))
                        if job is not None and job.status == "queued":
                            job.status = "cancelled"
                            self._persist_journal()
                self._queue.task_done()
        elif not self._sentinel_enqueued:
            self.drain(timeout=timeout, raise_errors=False)
        if not self._sentinel_enqueued and self._worker is not None and self._worker.is_alive():
            self._queue.put(_STOP)
            self._sentinel_enqueued = True
        if self._worker is not None:
            self._worker.join(timeout=timeout)
        if self._worker is None or not self._worker.is_alive():
            self._closed = True
        if drain and self.retirement_policy is not None and self._allow_retirement:
            self._apply_retirement_results(self.retirement_policy.sweep())
        results = self.poll(raise_errors=False)
        if raise_errors:
            failed = next((result for result in results if result.status == "failed"), None)
            if failed is not None:
                raise ArtifactUploadError(failed.error or "checkpoint artifact upload failed")
        return results


class WandbCheckpointUploader:
    """Create one W&B artifact from a verified immutable checkpoint snapshot."""

    def __init__(
        self,
        wandb_module: Any,
        run: Any,
        *,
        artifact_prefix: str,
        allow_commit_receipts: bool = True,
    ) -> None:
        if not callable(getattr(run, "log_artifact", None)):
            raise ValueError("W&B run must provide log_artifact")
        self.wandb = wandb_module
        self.run = run
        prefix = re.sub(r"[^A-Za-z0-9_.-]+", "-", str(artifact_prefix)).strip("-.")
        self.artifact_prefix = prefix or "simpletuner"
        self.allow_commit_receipts = bool(allow_commit_receipts)

    def __call__(self, snapshot: CheckpointSnapshot) -> Any:
        if not snapshot.verify():
            raise IncompleteCheckpointError("checkpoint changed after its upload snapshot was captured")
        artifact = self.wandb.Artifact(
            f"{self.artifact_prefix}-{snapshot.checkpoint_name}",
            type="model-checkpoint",
            metadata={
                "checkpoint": snapshot.checkpoint_name,
                "step": snapshot.step,
                "snapshot_checksum": snapshot.snapshot_checksum,
                "file_count": len(snapshot.files),
            },
        )
        artifact.add_dir(snapshot.checkpoint_path, name="checkpoint", policy="immutable")
        with tempfile.TemporaryDirectory(prefix="simpletuner-wandb-checkpoint-") as directory:
            manifest_path = Path(directory) / "simpletuner-checkpoint-manifest.json"
            manifest_path.write_text(
                json.dumps(snapshot.to_manifest(), indent=2, sort_keys=True),
                encoding="utf-8",
            )
            artifact.add_file(
                str(manifest_path),
                name="simpletuner-checkpoint-manifest.json",
                policy="mutable",
            )
        pending = self.run.log_artifact(artifact)
        wait_for_commit = getattr(pending, "wait", None)
        if callable(wait_for_commit):
            committed = wait_for_commit()
            remote = committed if committed is not None else pending
        else:
            remote = pending
        try:
            state = str(getattr(remote, "state", "")).upper()
        except Exception:
            return remote
        if state != "COMMITTED" or not self.allow_commit_receipts:
            return remote

        def _optional_remote_value(name: str) -> Optional[str]:
            try:
                value = getattr(remote, name, None)
            except Exception:
                return None
            return str(value) if value not in (None, "") else None

        return CommittedArtifactReceipt(
            state=state,
            snapshot_checksum=snapshot.snapshot_checksum,
            artifact_name=_optional_remote_value("name"),
            version=_optional_remote_value("version"),
            digest=_optional_remote_value("digest"),
            commit_hash=_optional_remote_value("commit_hash"),
        )


__all__ = [
    "ArtifactUploadError",
    "ArtifactUploadManager",
    "ArtifactUploadStatus",
    "CheckpointFile",
    "CheckpointRetirementResult",
    "CheckpointSnapshot",
    "CommittedArtifactReceipt",
    "IncompleteCheckpointError",
    "VerifiedCheckpointRetirement",
    "WandbCheckpointUploader",
]

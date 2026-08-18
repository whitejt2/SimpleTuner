"""Weights & Biases sink for tracker-neutral diagnostics snapshots."""

from __future__ import annotations

import hashlib
import logging
import os
import re
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence

from PIL import Image

from simpletuner.helpers.training.artifact_redaction import (
    DEFAULT_MAX_LOG_BYTES,
    redact_text,
    stage_redacted_artifacts,
)
from simpletuner.helpers.training.diagnostics import (
    DiagnosticNamespace,
    DiagnosticsCollector,
    DiagnosticsSnapshot,
)


logger = logging.getLogger(__name__)

_MEDIA_SEGMENT_PATTERN = re.compile(r"[^a-zA-Z0-9_.-]+")
_FAILURE_POLICIES = {"warn", "raise", "disable"}


@dataclass(frozen=True, slots=True)
class WandbRunIdentity:
    run_id: Optional[str]
    run_name: Optional[str]
    resumed: bool
    mode: str


def _tracker_name(tracker: Any) -> str:
    return str(getattr(tracker, "name", "")).strip().lower()


def _find_tracker(accelerator: Any, name: str) -> Any:
    expected = name.strip().lower()
    for tracker in getattr(accelerator, "trackers", ()) or ():
        if _tracker_name(tracker) == expected:
            return tracker
    return None


def _wandb_run(tracker: Any) -> Any:
    if tracker is None:
        return None
    for attribute in ("tracker", "run"):
        candidate = getattr(tracker, attribute, None)
        if candidate is not None:
            return candidate
    return None


def _unstarted_accelerate_wandb_tracker(tracker: Any) -> bool:
    tracker_type = type(tracker)
    return (
        tracker is not None
        and tracker_type.__name__ == "WandBTracker"
        and tracker_type.__module__.startswith("accelerate.")
        and _wandb_run(tracker) is None
    )


def _run_identity(tracker: Any) -> WandbRunIdentity:
    run = _wandb_run(tracker)
    settings = getattr(run, "settings", None)
    mode = getattr(settings, "mode", None) or os.environ.get("WANDB_MODE") or "online"
    return WandbRunIdentity(
        run_id=getattr(run, "id", None),
        run_name=getattr(run, "name", None),
        resumed=bool(getattr(run, "resumed", False)),
        mode=str(mode),
    )


def wandb_requested(report_to: Any) -> bool:
    if isinstance(report_to, str):
        requested = {part.strip().lower() for part in report_to.split(",")}
        return bool({"wandb", "all"} & requested)
    if isinstance(report_to, Sequence):
        return any(str(item).strip().lower() == "wandb" for item in report_to)
    return False


def _safe_media_segment(value: Any) -> str:
    raw = str(value or "untitled").strip() or "untitled"
    safe = _MEDIA_SEGMENT_PATTERN.sub("_", raw).strip("_.-") or "untitled"
    if len(safe) <= 64:
        return safe
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:10]
    return f"{safe[:53]}-{digest}"


def _resolution_label(resolution: Any) -> str:
    if isinstance(resolution, (tuple, list)) and len(resolution) >= 2:
        return f"{resolution[0]}x{resolution[1]}"
    return str(resolution)


class WandbDiagnosticsSink:
    """Own direct W&B emissions on rank zero with explicit failure policy."""

    def __init__(
        self,
        accelerator: Any,
        *,
        enabled: bool,
        failure_policy: str = "warn",
        wandb_module: Any = None,
    ) -> None:
        if failure_policy not in _FAILURE_POLICIES:
            raise ValueError(f"wandb failure policy must be one of: {sorted(_FAILURE_POLICIES)}")
        self.accelerator = accelerator
        self.enabled = bool(enabled)
        self.failure_policy = failure_policy
        self.is_owner = bool(getattr(accelerator, "is_main_process", True))
        self.tracker = _find_tracker(accelerator, "wandb") if self.enabled and self.is_owner else None
        self._wandb = wandb_module
        self._last_optimizer_step: Optional[int] = None

        if not self.enabled:
            self.status = "disabled"
        elif not self.is_owner:
            self.status = "non_owner"
        elif self.tracker is None or _unstarted_accelerate_wandb_tracker(self.tracker):
            self.status = "unavailable"
            logger.warning("W&B diagnostics were requested, but no initialized W&B tracker is available")
        else:
            self.status = "active"

        self.run_identity = _run_identity(self.tracker)

    def _wandb_module(self) -> Any:
        if self._wandb is None:
            import wandb

            self._wandb = wandb
        return self._wandb

    def _handle_failure(self, operation: str, error: Exception) -> bool:
        logger.error("W&B diagnostics %s failed: %s", operation, redact_text(str(error)))
        if self.failure_policy == "raise":
            raise error
        if self.failure_policy == "disable":
            self.status = "disabled_after_error"
        else:
            self.status = "error"
        return False

    def _can_emit(self) -> bool:
        return self.enabled and self.is_owner and self.tracker is not None and self.status != "disabled_after_error"

    def emit(self, snapshot: DiagnosticsSnapshot, *, media: Optional[Mapping[str, Any]] = None) -> bool:
        """Emit one optimizer-step payload with an explicit global step."""

        if not self._can_emit():
            return False
        if self._last_optimizer_step is not None and snapshot.step <= self._last_optimizer_step:
            logger.warning(
                "W&B diagnostics skipped duplicate or regressing optimizer step %s (last=%s)",
                snapshot.step,
                self._last_optimizer_step,
            )
            return False
        payload = dict(snapshot.metrics)
        for key, value in (media or {}).items():
            if key in payload:
                raise ValueError(f"W&B media key conflicts with scalar diagnostic: {key}")
            payload[str(key)] = value
        try:
            self.tracker.log(payload, step=snapshot.step)
        except Exception as error:
            return self._handle_failure("step logging", error)
        self._last_optimizer_step = snapshot.step
        self.status = "active"
        return True

    def build_validation_payload(
        self,
        validation_images: Mapping[str, Sequence[Any]],
        validation_resolutions: Sequence[Any],
        *,
        layout: str,
    ) -> dict[str, Any]:
        wandb_module = self._wandb_module()
        resolution_labels = [_resolution_label(resolution) for resolution in validation_resolutions]
        normalized_layout = str(layout or "gallery").strip().lower()
        if normalized_layout == "table":
            table = wandb_module.Table(columns=["prompt", *resolution_labels])
            for prompt, images in validation_images.items():
                row = [str(prompt)]
                for index, resolution in enumerate(resolution_labels):
                    if index >= len(images):
                        row.append(None)
                        continue
                    image = images[index]
                    if isinstance(image, list) and image and isinstance(image[0], Image.Image):
                        image = image[0]
                    row.append(wandb_module.Image(image, caption=f"{prompt} - {resolution}"))
                table.add_data(*row)
            return {"validation/images_table": table}
        if normalized_layout != "gallery":
            raise ValueError("W&B validation image layout must be 'gallery' or 'table'")

        payload: dict[str, Any] = {}
        for prompt, images in validation_images.items():
            prompt_segment = _safe_media_segment(prompt)
            for index, image in enumerate(images):
                if isinstance(image, list) and image and isinstance(image[0], Image.Image):
                    image = image[0]
                resolution = resolution_labels[index] if index < len(resolution_labels) else "unknown"
                key = f"validation/images/{prompt_segment}/{index}_{_safe_media_segment(resolution)}"
                payload[key] = wandb_module.Image(image, caption=f"{prompt} - {resolution}")
        return payload

    def emit_validation(
        self,
        validation_images: Mapping[str, Sequence[Any]],
        validation_resolutions: Sequence[Any],
        *,
        layout: str,
        step: int,
    ) -> bool:
        if not self._can_emit():
            return False
        try:
            payload = self.build_validation_payload(
                validation_images,
                validation_resolutions,
                layout=layout,
            )
            if not payload:
                return False
            self.tracker.log(payload, step=step)
        except Exception as error:
            return self._handle_failure("validation media logging", error)
        self.status = "active"
        return True

    def upload_redacted_run_artifacts(
        self,
        *,
        config: Any,
        logs: Optional[Mapping[str, Any]] = None,
        enabled: bool,
        artifact_name: str,
        include_config: bool = True,
        max_log_bytes: int = DEFAULT_MAX_LOG_BYTES,
    ) -> bool:
        """Upload explicitly enabled redacted config/log files without touching sources."""

        if not enabled or not self._can_emit():
            return False
        run = _wandb_run(self.tracker)
        log_artifact = getattr(run, "log_artifact", None) or getattr(self.tracker, "log_artifact", None)
        if not callable(log_artifact):
            return self._handle_failure("run artifact upload", RuntimeError("W&B run cannot log artifacts"))
        try:
            with stage_redacted_artifacts(
                config,
                logs,
                max_log_bytes=max_log_bytes,
                include_config=include_config,
            ) as staged:
                artifact = self._wandb_module().Artifact(
                    artifact_name,
                    type="run-diagnostics",
                    metadata={
                        "run_id": self.run_identity.run_id,
                        "mode": self.run_identity.mode,
                        "redacted": True,
                    },
                )
                for path in staged.files:
                    remote_name = "config.json" if path.name == "config.json" else f"logs/{path.name}"
                    artifact.add_file(str(path), name=remote_name, policy="mutable")
                log_artifact(artifact)
        except Exception as error:
            return self._handle_failure("run artifact upload", error)
        self.status = "active"
        return True

    def create_checkpoint_uploader(self, artifact_prefix: str):
        """Build a checkpoint uploader bound to this sink's active W&B run."""

        if not self._can_emit():
            raise RuntimeError("an active rank-zero W&B run is required for checkpoint artifacts")
        run = _wandb_run(self.tracker)
        if run is None:
            raise RuntimeError("the active W&B tracker does not expose its run")
        from simpletuner.helpers.training.wandb_artifacts import WandbCheckpointUploader

        remote_commit_mode = str(self.run_identity.mode).strip().lower() not in {
            "disabled",
            "dryrun",
            "offline",
        }
        return WandbCheckpointUploader(
            self._wandb_module(),
            run,
            artifact_prefix=artifact_prefix,
            allow_commit_receipts=remote_commit_mode,
        )


def log_non_wandb_trackers(accelerator: Any, snapshot: DiagnosticsSnapshot) -> None:
    """Log a snapshot to every initialized tracker except W&B."""

    payload = dict(snapshot.metrics)
    for tracker in getattr(accelerator, "trackers", ()) or ():
        if _tracker_name(tracker) == "wandb":
            continue
        try:
            tracker.log(payload, step=snapshot.step)
        except Exception as error:
            logger.error("Tracker %s diagnostics logging failed: %s", _tracker_name(tracker) or "unknown", error)


def _categorize_metric(name: str) -> tuple[DiagnosticNamespace, str]:
    normalized = str(name).strip().lower()
    known = {
        "train_loss": (DiagnosticNamespace.TRAIN, "loss"),
        "optimization_loss": (DiagnosticNamespace.TRAIN, "optimization_loss"),
        "diffusion_loss": (DiagnosticNamespace.TRAIN, "diffusion_loss"),
        "regularisation_loss": (DiagnosticNamespace.TRAIN, "regularisation_loss"),
        "epoch": (DiagnosticNamespace.TRAIN, "epoch"),
        "learning_rate": (DiagnosticNamespace.OPTIMIZER, "learning_rate"),
        "lyrics_embedder_learning_rate": (DiagnosticNamespace.OPTIMIZER, "lyrics_embedder_learning_rate"),
        "ema_decay_value": (DiagnosticNamespace.OPTIMIZER, "ema_decay"),
        "prodigy_d": (DiagnosticNamespace.OPTIMIZER, "prodigy_d"),
        "prodigy_effective_lr": (DiagnosticNamespace.OPTIMIZER, "prodigy_effective_lr"),
        "batch_size": (DiagnosticNamespace.DATA, "batch_size"),
        "gradient_accumulation_steps": (DiagnosticNamespace.DATA, "gradient_accumulation_steps"),
        "world_size": (DiagnosticNamespace.DATA, "world_size"),
    }
    if normalized in known:
        return known[normalized]
    if normalized.startswith("loss/val/"):
        return DiagnosticNamespace.VALIDATION, f"loss_{normalized.removeprefix('loss/val/')}"
    if normalized.startswith("aux_loss/"):
        normalized = normalized.removeprefix("aux_loss/")
    if "crepa" in normalized or "repa" in normalized:
        return DiagnosticNamespace.CREPA, normalized.replace("crepa_", "").replace("repa_", "")
    if normalized.startswith("identity_") or "identity_loss" in normalized:
        return DiagnosticNamespace.IDENTITY, normalized.removeprefix("identity_")
    if normalized.startswith("dense_"):
        return DiagnosticNamespace.DENSE, normalized.removeprefix("dense_")
    if normalized.startswith("sfad/"):
        return DiagnosticNamespace.SFAD, normalized.removeprefix("sfad/")
    if normalized.endswith("_per_second") or "throughput" in normalized:
        return DiagnosticNamespace.PERFORMANCE, normalized
    if "cache" in normalized:
        return DiagnosticNamespace.CACHE, normalized.replace("_cache_", "_").replace("cache_", "")
    if normalized.startswith("memory_") or normalized.startswith("gpu_"):
        return DiagnosticNamespace.GPU, normalized.removeprefix("gpu_")
    if "quantization" in normalized or "compile" in normalized:
        return DiagnosticNamespace.RUNTIME, normalized
    if normalized.endswith("_seconds") or normalized.endswith("_milliseconds"):
        return DiagnosticNamespace.TIMING, normalized
    if "grad" in normalized or normalized.endswith("_lr"):
        return DiagnosticNamespace.OPTIMIZER, normalized
    return DiagnosticNamespace.AUXILIARY, normalized


def snapshot_from_step_metrics(
    step: int,
    metrics: Mapping[str, Any],
    *,
    max_metrics: int = 256,
) -> DiagnosticsSnapshot:
    """Convert existing trainer metric names into stable diagnostics groups."""

    collector = DiagnosticsCollector(step=step, max_metrics=max_metrics)
    grouped: dict[DiagnosticNamespace, dict[str, Any]] = {}
    for name, value in metrics.items():
        namespace, metric_name = _categorize_metric(str(name))
        grouped.setdefault(namespace, {})[metric_name] = value
    for namespace in DiagnosticNamespace:
        if namespace in grouped:
            collector.contribute(namespace, grouped[namespace])
    return collector.snapshot()


__all__ = [
    "WandbDiagnosticsSink",
    "WandbRunIdentity",
    "log_non_wandb_trackers",
    "snapshot_from_step_metrics",
    "wandb_requested",
]

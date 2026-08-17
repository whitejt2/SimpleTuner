"""Read-only aggregation and preflight for the experimental Projects catalog."""

from __future__ import annotations

import copy
import importlib.util
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Mapping, Optional, Tuple
from urllib.parse import quote

from .experimental_registry import (
    ExperimentalFeature,
    ExperimentalRegistry,
    FeatureReadiness,
    UpstreamLifecycle,
    experimental_registry,
)
from .field_registry_wrapper import lazy_field_registry


@dataclass(frozen=True)
class PreflightCheck:
    """One structured, user-actionable readiness result."""

    code: str
    message: str
    readiness: FeatureReadiness


@dataclass(frozen=True)
class ExperimentalTaskStatus:
    """Public-safe readiness row for one task in a multi-asset project."""

    task: str
    asset: str
    selected: bool
    download_state: str
    target_state: str
    readiness: str


@dataclass(frozen=True)
class WandbArtifactProjectStatus:
    """Path-free aggregate of the local W&B checkpoint upload journal."""

    journal_state: str
    queued: int = 0
    uploading: int = 0
    succeeded: int = 0
    failed: int = 0
    cancelled: int = 0
    verified: int = 0
    retired: int = 0
    retained: int = 0
    last_error: Optional[str] = None


@dataclass(frozen=True)
class ExperimentalProject:
    """Configuration-aware view of static experimental feature metadata."""

    slug: str
    title: str
    summary: str
    enabled: bool
    readiness: FeatureReadiness
    lifecycle: UpstreamLifecycle
    checks: Tuple[PreflightCheck, ...]
    canonical_fields: Tuple[Any, ...]
    configure_url: str
    documentation_url: str
    issue_url: str
    task_statuses: Tuple[ExperimentalTaskStatus, ...] = ()
    artifact_status: Optional[WandbArtifactProjectStatus] = None


DependencyProbe = Callable[[str], bool]
CapabilityProbe = Callable[[str], bool]
FeatureProbe = Callable[[ExperimentalFeature, Dict[str, Any]], Iterable[PreflightCheck]]


def _installed_dependency(name: str) -> bool:
    return importlib.util.find_spec(name.replace("-", "_")) is not None


def _runtime_capability(name: str) -> bool:
    if name == "datasets":
        return _installed_dependency("datasets")
    if name == "cuda":
        try:
            import torch

            return bool(torch.cuda.is_available())
        except ImportError:
            return False
    return name in {
        "krea2",
        "transformer-hidden-states",
        "vision-decode",
        "streaming",
        "manifest-cache",
        "diagnostics",
        "artifacts",
        "tracker",
        "captions",
        "tokenizer",
        "embedding-cache",
        "peft",
        "optimizer-step-hook",
        "deterministic-resume",
    }


def huggingface_streaming_preflight(
    _feature: ExperimentalFeature,
    config: Dict[str, Any],
) -> Tuple[PreflightCheck, ...]:
    """Read bounded-streaming readiness from the canonical dataset plan."""

    from .dataset_service import inspect_huggingface_streaming_project

    state = inspect_huggingface_streaming_project(config)
    if state["plan_status"] == "not_configured" or (
        state["plan_status"] == "ready" and not state["datasets"]
    ):
        return ()
    if state["plan_status"] in {"missing", "invalid"}:
        return (
            PreflightCheck(
                code="dataset_plan_unavailable",
                message="The configured dataset plan is missing or invalid.",
                readiness=FeatureReadiness.BLOCKED,
            ),
        )

    checks = []
    for dataset in state["datasets"]:
        status = dataset.get("status")
        dataset_id = dataset.get("id", "dataset")
        if status == "configuration_required":
            checks.append(
                PreflightCheck(
                    code="streaming_configuration_required",
                    message=f"Dataset '{dataset_id}' requires a finite bound or reusable manifest.",
                    readiness=FeatureReadiness.NEEDS_CONFIGURATION,
                )
            )
        elif status == "preflight_required":
            checks.append(
                PreflightCheck(
                    code="manifest_preflight_required",
                    message=f"Dataset '{dataset_id}' is configured; run its scan/preflight to build the manifest.",
                    readiness=FeatureReadiness.NEEDS_CONFIGURATION,
                )
            )
        elif status == "stale":
            checks.append(
                PreflightCheck(
                    code="manifest_stale",
                    message=f"Dataset '{dataset_id}' has a stale manifest that must be rebuilt.",
                    readiness=FeatureReadiness.NEEDS_CONFIGURATION,
                )
            )
        elif status == "error":
            checks.append(
                PreflightCheck(
                    code="manifest_invalid",
                    message=f"Dataset '{dataset_id}' has an invalid manifest.",
                    readiness=FeatureReadiness.BLOCKED,
                )
            )
    return tuple(checks)


def sapiens2_identity_preflight(
    _feature: ExperimentalFeature,
    config: Dict[str, Any],
) -> Tuple[PreflightCheck, ...]:
    """Report public-safe identity reference readiness without loading models or images."""

    enabled = bool(config.get("sapiens2_identity_anchor_enabled", config.get("--sapiens2_identity_anchor_enabled")))
    if not enabled:
        return ()
    reference_dir = config.get("sapiens2_identity_reference_dir") or config.get("--sapiens2_identity_reference_dir")
    reference_map = config.get("sapiens2_identity_reference_map") or config.get("--sapiens2_identity_reference_map")
    if isinstance(reference_map, str) and reference_map.strip():
        try:
            reference_map = json.loads(reference_map)
        except json.JSONDecodeError:
            return (
                PreflightCheck(
                    code="invalid_reference_map",
                    message="Sapiens2 identity reference map is not a valid JSON object.",
                    readiness=FeatureReadiness.BLOCKED,
                ),
            )
    if reference_map is not None and not isinstance(reference_map, Mapping):
        return (
            PreflightCheck(
                code="invalid_reference_map",
                message="Sapiens2 identity reference map must map backend IDs to directories.",
                readiness=FeatureReadiness.BLOCKED,
            ),
        )
    roots = [str(reference_dir)] if reference_dir else []
    roots.extend(str(path) for path in (reference_map or {}).values() if path)
    if not roots:
        return (
            PreflightCheck(
                code="missing_references",
                message="Configure a shared or per-backend Sapiens2 identity reference directory.",
                readiness=FeatureReadiness.NEEDS_CONFIGURATION,
            ),
        )
    supported = {".bmp", ".jpeg", ".jpg", ".png", ".webp"}
    missing = []
    for value in roots:
        root = Path(value).expanduser()
        try:
            usable = root.is_dir() and any(
                candidate.is_file() and candidate.suffix.lower() in supported for candidate in root.iterdir()
            )
        except OSError:
            usable = False
        if not usable:
            missing.append(value)
    if missing:
        return (
            PreflightCheck(
                code="missing_reference_assets",
                message="One or more Sapiens2 identity reference directories are missing or contain no images.",
                readiness=FeatureReadiness.NEEDS_CONFIGURATION,
            ),
        )
    return ()


class ExperimentalProjectsService:
    """Derive catalog state without mutating configuration or acquiring assets."""

    _READINESS_PRIORITY = {
        FeatureReadiness.DISABLED: 0,
        FeatureReadiness.READY: 0,
        FeatureReadiness.NEEDS_CONFIGURATION: 1,
        FeatureReadiness.BLOCKED: 2,
        FeatureReadiness.UNAVAILABLE: 3,
    }

    def __init__(
        self,
        registry: ExperimentalRegistry = experimental_registry,
        field_registry=None,
        dependency_probe: DependencyProbe = _installed_dependency,
        capability_probe: Optional[CapabilityProbe] = None,
        preflight_probes: Optional[Mapping[str, FeatureProbe]] = None,
    ) -> None:
        self._registry = registry
        self._field_registry = field_registry or lazy_field_registry
        self._dependency_probe = dependency_probe
        self._capability_probe = capability_probe or _runtime_capability
        self._preflight_probes = {
            "sapiens2-identity": sapiens2_identity_preflight,
            "hf-streaming-manifest": huggingface_streaming_preflight,
        }
        self._preflight_probes.update(dict(preflight_probes or {}))

    @staticmethod
    def _config_value(config: Mapping[str, Any], field_name: str) -> Any:
        if field_name in config:
            return config[field_name]
        return config.get(f"--{field_name}")

    def _enabled(self, feature: ExperimentalFeature, config: Mapping[str, Any]) -> bool:
        if feature.slug == "hf-streaming-manifest":
            from .dataset_service import inspect_huggingface_streaming_project

            return bool(inspect_huggingface_streaming_project(config)["enabled"])
        if feature.slug == "wandb-diagnostics":
            report_to = self._config_value(config, "report_to")
            if isinstance(report_to, str):
                return bool({"wandb", "all"} & {item.strip().lower() for item in report_to.split(",")})
            if isinstance(report_to, (list, tuple, set)):
                return any(str(item).strip().lower() in {"wandb", "all"} for item in report_to)
            return False
        if feature.enable_field is None:
            return False
        return bool(self._config_value(config, feature.enable_field))

    def _checks(self, feature: ExperimentalFeature, config: Mapping[str, Any]) -> Tuple[PreflightCheck, ...]:
        checks = []
        model_family = self._config_value(config, "model_family")
        if feature.supported_model_families and model_family and model_family not in feature.supported_model_families:
            checks.append(
                PreflightCheck(
                    code="incompatible_model_family",
                    message=f"{feature.title} does not support model family '{model_family}'.",
                    readiness=FeatureReadiness.BLOCKED,
                )
            )

        for dependency in feature.required_dependencies:
            if not self._dependency_probe(dependency):
                checks.append(
                    PreflightCheck(
                        code="missing_dependency",
                        message=f"Required dependency '{dependency}' is unavailable.",
                        readiness=FeatureReadiness.UNAVAILABLE,
                    )
                )

        for capability in feature.required_capabilities:
            if not self._capability_probe(capability):
                checks.append(
                    PreflightCheck(
                        code="missing_capability",
                        message=f"Required capability '{capability}' is unavailable.",
                        readiness=FeatureReadiness.UNAVAILABLE,
                    )
                )

        probe = self._preflight_probes.get(feature.slug)
        if probe is not None:
            probe_config = copy.deepcopy(dict(config))
            checks.extend(tuple(probe(feature, probe_config)))
        return tuple(checks)

    def _readiness(self, enabled: bool, checks: Tuple[PreflightCheck, ...]) -> FeatureReadiness:
        if checks:
            return max((check.readiness for check in checks), key=self._READINESS_PRIORITY.__getitem__)
        return FeatureReadiness.READY if enabled else FeatureReadiness.DISABLED

    def _dense_task_statuses(self, config: Mapping[str, Any]) -> Tuple[ExperimentalTaskStatus, ...]:
        from simpletuner.helpers.training.sapiens2 import SAPIENS2_DENSE_1B_ASSETS

        configured = self._config_value(config, "sapiens2_dense_anchor_tasks")
        if configured is None:
            configured = list(SAPIENS2_DENSE_1B_ASSETS)
        elif isinstance(configured, str):
            configured = [item.strip() for item in configured.split(",") if item.strip()]
        selected_tasks = set(configured if isinstance(configured, (list, tuple, set)) else ())
        configured_hub = self._config_value(config, "cache_dir")
        if configured_hub:
            hub_root = Path(str(configured_hub)).expanduser()
        elif os.environ.get("HF_HUB_CACHE"):
            hub_root = Path(os.environ["HF_HUB_CACHE"]).expanduser()
        else:
            hub_root = Path(os.environ.get("HF_HOME", "~/.cache/huggingface")).expanduser() / "hub"
        configured_targets = self._config_value(config, "sapiens2_dense_target_cache_dir")
        target_root = Path(str(configured_targets or "~/.cache/simpletuner/sapiens2_dense")).expanduser()
        marker = {}
        marker_path = target_root / ".sapiens2_dense_status.json"
        try:
            marker = json.loads(marker_path.read_text(encoding="utf-8")) if marker_path.is_file() else {}
        except (OSError, json.JSONDecodeError):
            marker = {}
        marker_tasks = marker.get("tasks", {}) if marker.get("schema_version") == 1 else {}
        sample_count = marker.get("sample_count", 0)

        rows = []
        for task, asset in SAPIENS2_DENSE_1B_ASSETS.items():
            repo_folder = f"models--{asset.repo_id.replace('/', '--')}"
            snapshot = hub_root / repo_folder / "snapshots" / asset.revision
            has_config = (snapshot / "config.json").is_file()
            has_processor = (snapshot / "preprocessor_config.json").is_file()
            has_weights = any(snapshot.glob("*.safetensors")) or any(snapshot.glob("*.bin"))
            download_state = "cached" if has_config and has_processor and has_weights else "download required"
            task_marker = marker_tasks.get(task, {}) if isinstance(marker_tasks, Mapping) else {}
            target_complete = (
                isinstance(sample_count, int)
                and sample_count > 0
                and task_marker.get("revision") == asset.revision
                and task_marker.get("target_count") == sample_count
            )
            target_state = "complete" if target_complete else "preflight required"
            selected = task in selected_tasks
            if not selected:
                readiness = "disabled"
            elif download_state == "cached" and target_complete:
                readiness = "ready"
            elif download_state != "cached":
                readiness = "download required"
            else:
                readiness = "preflight required"
            rows.append(
                ExperimentalTaskStatus(
                    task=task,
                    asset=asset.repo_id,
                    selected=selected,
                    download_state=download_state,
                    target_state=target_state,
                    readiness=readiness,
                )
            )
        return tuple(rows)

    def _wandb_artifact_status(self, config: Mapping[str, Any]) -> WandbArtifactProjectStatus:
        output_dir = self._config_value(config, "output_dir")
        if not output_dir:
            return WandbArtifactProjectStatus(journal_state="not configured")
        journal = Path(str(output_dir)).expanduser() / ".wandb-checkpoint-artifacts.json"
        if not journal.is_file():
            return WandbArtifactProjectStatus(journal_state="idle")
        try:
            if journal.stat().st_size > 4 * 1024 * 1024:
                raise ValueError("upload journal exceeds the safe status display limit")
            payload = json.loads(journal.read_text(encoding="utf-8"))
            if payload.get("version") != 1 or not isinstance(payload.get("jobs"), list):
                raise ValueError("upload journal format is unsupported")
        except (OSError, ValueError, json.JSONDecodeError):
            return WandbArtifactProjectStatus(journal_state="unreadable")

        counts = {name: 0 for name in ("queued", "uploading", "succeeded", "failed", "cancelled")}
        verified = retired = retained = 0
        last_error = None
        for job in payload["jobs"]:
            if not isinstance(job, Mapping):
                continue
            status = str(job.get("status", ""))
            if status in counts:
                counts[status] += 1
            verified += int(bool(job.get("remote_committed")))
            retired += int(job.get("retirement_status") == "retired")
            retained += int(job.get("retirement_status") == "retained")
            if status == "failed" and job.get("error"):
                from simpletuner.helpers.training.artifact_redaction import redact_text

                last_error = redact_text(str(job["error"]))[:500]
        return WandbArtifactProjectStatus(
            journal_state="active",
            verified=verified,
            retired=retired,
            retained=retained,
            last_error=last_error,
            **counts,
        )

    def _project(self, feature: ExperimentalFeature, config: Mapping[str, Any]) -> ExperimentalProject:
        enabled = self._enabled(feature, config)
        checks = self._checks(feature, config)
        canonical_fields = tuple(
            field
            for field_name in feature.field_names
            if (field := self._field_registry.get_field(field_name)) is not None
        )
        focus = feature.canonical_anchor.removeprefix("#")
        configure_url = f"/web/trainer?field={quote(focus)}#{quote(feature.canonical_tab)}"
        return ExperimentalProject(
            slug=feature.slug,
            title=feature.title,
            summary=feature.summary,
            enabled=enabled,
            readiness=self._readiness(enabled, checks),
            lifecycle=feature.lifecycle,
            checks=checks,
            canonical_fields=canonical_fields,
            configure_url=configure_url,
            documentation_url=feature.documentation_url,
            issue_url=feature.issue_url,
            task_statuses=self._dense_task_statuses(config) if feature.slug == "sapiens2-dense-anchors" else (),
            artifact_status=self._wandb_artifact_status(config) if feature.slug == "wandb-diagnostics" else None,
        )

    def list_features(self, config: Optional[Mapping[str, Any]] = None) -> Tuple[ExperimentalProject, ...]:
        active_config = config or {}
        return tuple(self._project(feature, active_config) for feature in self._registry.list_features())

    def get_feature(self, slug: str, config: Optional[Mapping[str, Any]] = None) -> ExperimentalProject:
        return self._project(self._registry.get(slug), config or {})


experimental_projects_service = ExperimentalProjectsService()


__all__ = [
    "ExperimentalProject",
    "ExperimentalTaskStatus",
    "WandbArtifactProjectStatus",
    "ExperimentalProjectsService",
    "PreflightCheck",
    "experimental_projects_service",
    "sapiens2_identity_preflight",
]

"""Read-only aggregation and preflight for the experimental Projects catalog."""

from __future__ import annotations

import copy
import importlib.util
import json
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


DependencyProbe = Callable[[str], bool]
CapabilityProbe = Callable[[str], bool]
FeatureProbe = Callable[[ExperimentalFeature, Dict[str, Any]], Iterable[PreflightCheck]]


def _installed_dependency(name: str) -> bool:
    return importlib.util.find_spec(name.replace("-", "_")) is not None


def _runtime_capability(name: str) -> bool:
    if name == "cuda":
        try:
            import torch

            return bool(torch.cuda.is_available())
        except ImportError:
            return False
    return name in {"krea2", "transformer-hidden-states", "vision-decode"}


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
        self._preflight_probes = {"sapiens2-identity": sapiens2_identity_preflight}
        self._preflight_probes.update(dict(preflight_probes or {}))

    @staticmethod
    def _config_value(config: Mapping[str, Any], field_name: str) -> Any:
        if field_name in config:
            return config[field_name]
        return config.get(f"--{field_name}")

    def _enabled(self, feature: ExperimentalFeature, config: Mapping[str, Any]) -> bool:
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
        )

    def list_features(self, config: Optional[Mapping[str, Any]] = None) -> Tuple[ExperimentalProject, ...]:
        active_config = config or {}
        return tuple(self._project(feature, active_config) for feature in self._registry.list_features())

    def get_feature(self, slug: str, config: Optional[Mapping[str, Any]] = None) -> ExperimentalProject:
        return self._project(self._registry.get(slug), config or {})


experimental_projects_service = ExperimentalProjectsService()


__all__ = [
    "ExperimentalProject",
    "ExperimentalProjectsService",
    "PreflightCheck",
    "experimental_projects_service",
    "sapiens2_identity_preflight",
]

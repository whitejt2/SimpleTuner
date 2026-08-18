"""Metadata registry for features maintained by the SimpleTuner fork.

The registry deliberately stores no configuration values.  It points at the
canonical field registry and records only ownership, navigation, capability,
and lifecycle metadata used by the Projects catalog.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Iterable, Optional, Protocol, Tuple

from .field_registry_wrapper import lazy_field_registry


class UpstreamLifecycle(str, Enum):
    """Relationship between a fork feature and current upstream behavior."""

    MISSING = "missing"
    PARTIAL = "partial"
    EQUIVALENT = "equivalent"
    DEPRECATED = "deprecated"
    RETIRED = "retired"


class FeatureReadiness(str, Enum):
    """Configuration-aware state rendered by the Projects catalog."""

    READY = "ready"
    DISABLED = "disabled"
    NEEDS_CONFIGURATION = "needs_configuration"
    BLOCKED = "blocked"
    UNAVAILABLE = "unavailable"


class CanonicalFieldRegistry(Protocol):
    """Small field-registry surface needed for metadata validation."""

    def get_field(self, field_name: str): ...


@dataclass(frozen=True)
class ExperimentalFeature:
    """Static, public-safe metadata for one fork-owned feature."""

    slug: str
    title: str
    summary: str
    order: int
    lifecycle: UpstreamLifecycle
    field_names: Tuple[str, ...]
    canonical_tab: str
    canonical_anchor: str
    required_capabilities: Tuple[str, ...]
    required_dependencies: Tuple[str, ...]
    supported_model_families: Tuple[str, ...]
    documentation_url: str
    issue_url: str
    enable_field: Optional[str] = None


DEFAULT_EXPERIMENTAL_FEATURES: Tuple[ExperimentalFeature, ...] = (
    ExperimentalFeature(
        slug="cradio-repa",
        title="C-RADIO REPA",
        summary="C-RADIOv4-H representation alignment for Krea 2 training.",
        order=10,
        lifecycle=UpstreamLifecycle.PARTIAL,
        field_names=(
            "crepa_enabled",
            "crepa_encoder",
            "crepa_block_index",
            "crepa_lambda",
            "crepa_feature_source",
            "crepa_spatial_align",
        ),
        canonical_tab="training",
        canonical_anchor="#crepa_enabled",
        required_capabilities=("cuda", "krea2", "transformer-hidden-states"),
        required_dependencies=("transformers", "huggingface-hub"),
        supported_model_families=("krea2",),
        documentation_url="https://github.com/whitejt2/SimpleTuner/blob/main/documentation/experimental/PROJECTS.md#c-radio-repa",
        issue_url="https://github.com/whitejt2/SimpleTuner/issues/6",
        enable_field="crepa_enabled",
    ),
    ExperimentalFeature(
        slug="sapiens2-identity",
        title="Sapiens2 Identity Anchor",
        summary="Identity preservation using the frozen Sapiens2 1B encoder.",
        order=20,
        lifecycle=UpstreamLifecycle.PARTIAL,
        field_names=(
            "sapiens2_identity_anchor_enabled",
            "sapiens2_identity_repo",
            "sapiens2_identity_revision",
            "sapiens2_identity_reference_dir",
            "sapiens2_identity_cache_dir",
            "sapiens2_identity_reference_map",
            "sapiens2_identity_cache_map",
            "sapiens2_identity_weight",
            "sapiens2_identity_start_step",
            "sapiens2_identity_end_step",
            "sapiens2_identity_every_n_steps",
            "sapiens2_identity_ramp_start_step",
            "sapiens2_identity_ramp_steps",
            "sapiens2_identity_similarity_mode",
            "sapiens2_identity_decode_mode",
            "sapiens2_identity_keep_loaded",
            "sapiens2_identity_reload_each_event",
            "sapiens2_identity_max_reference_images",
            "sapiens2_identity_teacher_input_scale",
            "sapiens2_precision",
        ),
        canonical_tab="training",
        canonical_anchor="#sapiens2_identity_anchor_enabled",
        required_capabilities=("cuda", "krea2", "vision-decode"),
        required_dependencies=("transformers", "huggingface-hub", "safetensors"),
        supported_model_families=("krea2",),
        documentation_url="https://github.com/whitejt2/SimpleTuner/blob/main/documentation/experimental/PROJECTS.md#sapiens2-identity-anchor",
        issue_url="https://github.com/whitejt2/SimpleTuner/issues/5",
        enable_field="sapiens2_identity_anchor_enabled",
    ),
    ExperimentalFeature(
        slug="sapiens2-dense-anchors",
        title="Sapiens2 Dense Anchors",
        summary="Rotating pose, segmentation, normal, pointmap, and matting anchors.",
        order=30,
        lifecycle=UpstreamLifecycle.PARTIAL,
        field_names=(
            "sapiens2_dense_anchor_enabled",
            "sapiens2_model_size",
            "sapiens2_precision",
            "sapiens2_dense_anchor_tasks",
            "sapiens2_dense_anchor_weight",
            "sapiens2_dense_pose_weight",
            "sapiens2_dense_seg_weight",
            "sapiens2_dense_normal_weight",
            "sapiens2_dense_pointmap_weight",
            "sapiens2_dense_matting_weight",
            "sapiens2_dense_start_step",
            "sapiens2_dense_end_step",
            "sapiens2_dense_every_n_steps",
            "sapiens2_dense_target_cache_dir",
            "sapiens2_dense_strict_targets",
            "sapiens2_dense_predict_x0",
            "sapiens2_dense_decode_mode",
            "sapiens2_dense_keep_loaded",
            "sapiens2_dense_teacher_input_scale",
            "sapiens2_dense_pose_repo",
            "sapiens2_dense_pose_revision",
            "sapiens2_dense_seg_repo",
            "sapiens2_dense_seg_revision",
            "sapiens2_dense_normal_repo",
            "sapiens2_dense_normal_revision",
            "sapiens2_dense_pointmap_repo",
            "sapiens2_dense_pointmap_revision",
            "sapiens2_dense_matting_repo",
            "sapiens2_dense_matting_revision",
        ),
        canonical_tab="training",
        canonical_anchor="#sapiens2_dense_anchor_enabled",
        required_capabilities=("cuda", "krea2", "vision-decode"),
        required_dependencies=("transformers", "huggingface-hub", "safetensors"),
        supported_model_families=("krea2",),
        documentation_url="https://github.com/whitejt2/SimpleTuner/blob/main/documentation/experimental/PROJECTS.md#sapiens2-dense-anchors",
        issue_url="https://github.com/whitejt2/SimpleTuner/issues/7",
        enable_field="sapiens2_dense_anchor_enabled",
    ),
    ExperimentalFeature(
        slug="hf-streaming-manifest",
        title="Bounded Hugging Face Streaming",
        summary="Deterministic bounded manifests for streamed Hugging Face datasets.",
        order=40,
        lifecycle=UpstreamLifecycle.PARTIAL,
        field_names=("data_backend_config",),
        canonical_tab="datasets",
        canonical_anchor="#streaming",
        required_capabilities=("datasets", "streaming", "manifest-cache"),
        required_dependencies=("datasets",),
        supported_model_families=(),
        documentation_url="https://github.com/whitejt2/SimpleTuner/blob/main/documentation/experimental/PROJECTS.md#bounded-hugging-face-streaming",
        issue_url="https://github.com/whitejt2/SimpleTuner/issues/1",
    ),
    ExperimentalFeature(
        slug="wandb-diagnostics",
        title="W&B Diagnostics and Artifacts",
        summary="Structured diagnostics, bounded artifacts, and useful live run logs.",
        order=50,
        lifecycle=UpstreamLifecycle.PARTIAL,
        field_names=(
            "report_to",
            "tracker_project_name",
            "tracker_run_name",
            "wandb_failure_policy",
            "wandb_artifact_upload_config",
            "wandb_artifact_upload_logs",
            "wandb_artifact_max_log_bytes",
            "wandb_artifact_upload_checkpoints",
            "wandb_artifact_queue_size",
            "wandb_artifact_retries",
            "wandb_artifact_retry_delay_seconds",
            "wandb_artifact_delete_local_after_upload",
            "wandb_artifact_minimum_local_checkpoints",
        ),
        canonical_tab="publishing",
        canonical_anchor="#report_to",
        required_capabilities=("tracker", "artifacts", "diagnostics"),
        required_dependencies=("wandb",),
        supported_model_families=(),
        documentation_url="https://github.com/whitejt2/SimpleTuner/blob/main/documentation/experimental/PROJECTS.md#wandb-diagnostics-and-artifacts",
        issue_url="https://github.com/whitejt2/SimpleTuner/issues/2",
        enable_field="report_to",
    ),
    ExperimentalFeature(
        slug="sfad-caption-dropout",
        title="sFAD Caption Dropout",
        summary="Deterministic semantic-frequency-aware caption dropout with protected triggers.",
        order=60,
        lifecycle=UpstreamLifecycle.MISSING,
        field_names=(
            "sfad_caption_dropout_enabled",
            "sfad_protected_phrases",
            "sfad_case_sensitive",
            "sfad_p_min",
            "sfad_p_max",
            "sfad_alpha",
            "sfad_center",
            "sfad_warmup_steps",
            "sfad_full_strength_steps",
            "sfad_beta",
            "sfad_statistics_scope",
            "sfad_variant_count",
            "sfad_seed",
            "sfad_max_tokens",
            "sfad_max_pairs",
        ),
        canonical_tab="datasets",
        canonical_anchor="#sfad_caption_dropout_enabled",
        required_capabilities=("captions", "tokenizer", "embedding-cache"),
        required_dependencies=(),
        supported_model_families=(),
        documentation_url="https://github.com/whitejt2/SimpleTuner/blob/main/documentation/experimental/PROJECTS.md#sfad-caption-dropout",
        issue_url="https://github.com/whitejt2/SimpleTuner/issues/4",
        enable_field="sfad_caption_dropout_enabled",
    ),
    ExperimentalFeature(
        slug="lora-weight-noise",
        title="LoRA Weight Noise",
        summary="Deterministic post-step noise applied only to trainable adapter weights.",
        order=70,
        lifecycle=UpstreamLifecycle.MISSING,
        field_names=(
            "lora_weight_noise_enabled",
            "lora_weight_noise_mode",
            "lora_weight_noise_sigma",
            "lora_weight_noise_sigma_end",
            "lora_weight_noise_schedule",
            "lora_weight_noise_start_step",
            "lora_weight_noise_end_step",
            "lora_weight_noise_exclusions",
            "lora_weight_noise_seed",
            "lora_weight_noise_log_every",
        ),
        canonical_tab="model",
        canonical_anchor="#lora_weight_noise_enabled",
        required_capabilities=("peft", "optimizer-step-hook", "deterministic-resume"),
        required_dependencies=("peft",),
        supported_model_families=(),
        documentation_url="https://github.com/whitejt2/SimpleTuner/blob/main/documentation/experimental/PROJECTS.md#lora-weight-noise",
        issue_url="https://github.com/whitejt2/SimpleTuner/issues/8",
        enable_field="lora_weight_noise_enabled",
    ),
)


class ExperimentalRegistry:
    """Validated, deterministically ordered experimental feature metadata."""

    def __init__(
        self,
        features: Optional[Iterable[ExperimentalFeature]] = None,
        field_registry: Optional[CanonicalFieldRegistry] = None,
    ) -> None:
        self._field_registry = field_registry or lazy_field_registry
        candidates = tuple(features if features is not None else DEFAULT_EXPERIMENTAL_FEATURES)
        self._features = tuple(sorted(candidates, key=lambda feature: (feature.order, feature.slug)))
        self._validate()
        self._by_slug = {feature.slug: feature for feature in self._features}

    def _validate(self) -> None:
        seen = set()
        for feature in self._features:
            if feature.slug in seen:
                raise ValueError(f"duplicate experimental feature slug: {feature.slug}")
            seen.add(feature.slug)
            if not isinstance(feature.lifecycle, UpstreamLifecycle):
                raise ValueError(f"invalid upstream lifecycle for {feature.slug}")
            for field_name in feature.field_names:
                if self._field_registry.get_field(field_name) is None:
                    raise ValueError(f"unknown canonical field '{field_name}' for {feature.slug}")

    def list_features(self) -> Tuple[ExperimentalFeature, ...]:
        return self._features

    def get(self, slug: str) -> ExperimentalFeature:
        try:
            return self._by_slug[slug]
        except KeyError as exc:
            raise KeyError(f"unknown experimental feature: {slug}") from exc


experimental_registry = ExperimentalRegistry()


__all__ = [
    "ExperimentalFeature",
    "ExperimentalRegistry",
    "FeatureReadiness",
    "UpstreamLifecycle",
    "experimental_registry",
]

"""Precomputed Sapiens2 identity targets for decoded-x0 regularization."""

from __future__ import annotations

import hashlib
import json
import time
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from simpletuner.helpers.training.auxiliary_cache import (
    AuxiliaryCacheKey,
    AtomicTensorCache,
    ProgressHeartbeat,
)
from simpletuner.helpers.training.auxiliary_schedule import (
    SAPIENS2_IDENTITY_PRIORITY,
    AuxiliarySchedule,
    PeriodicAuxiliary,
)
from simpletuner.helpers.training.sapiens2 import (
    SAPIENS2_PRETRAIN_1B_REPO,
    SAPIENS2_PRETRAIN_1B_REVISION,
    Sapiens2AssetSpec,
    Sapiens2PretrainTeacher,
    Sapiens2TeacherManager,
)


IDENTITY_CACHE_SCHEMA_VERSION = 1
IDENTITY_SHARED_BACKEND = "__shared__"
IDENTITY_IMAGE_EXTENSIONS = frozenset({".bmp", ".jpeg", ".jpg", ".png", ".webp"})


def _config_value(config: Any, name: str, default=None):
    if isinstance(config, Mapping):
        return config.get(name, config.get(f"--{name}", default))
    return getattr(config, name, default)


def _config_bool(config: Any, name: str, default: bool = False) -> bool:
    value = _config_value(config, name, default)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"1", "true", "yes", "on"}:
            return True
        if normalized in {"0", "false", "no", "off", ""}:
            return False
        raise ValueError(f"{name} must be a boolean value")
    return bool(value)


def _parse_path_map(value: Any, *, field_name: str) -> dict[str, str]:
    if value in (None, ""):
        return {}
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{field_name} must be a JSON object mapping backend IDs to paths") from exc
    if not isinstance(value, Mapping):
        raise ValueError(f"{field_name} must be a JSON object mapping backend IDs to paths")
    result = {}
    for backend_id, path in value.items():
        backend_id = str(backend_id).strip()
        path = str(path).strip() if path is not None else ""
        if not backend_id or not path:
            raise ValueError(f"{field_name} cannot contain empty backend IDs or paths")
        result[backend_id] = path
    return result


@dataclass(frozen=True, slots=True)
class IdentityAnchorConfig:
    """Validated public configuration for the Sapiens2 pretrain 1B identity anchor."""

    enabled: bool = False
    repo_id: str = SAPIENS2_PRETRAIN_1B_REPO
    revision: str = SAPIENS2_PRETRAIN_1B_REVISION
    reference_dir: str | None = None
    cache_dir: str | None = None
    reference_map: Mapping[str, str] | None = None
    cache_map: Mapping[str, str] | None = None
    weight: float = 0.05
    start_step: int = 0
    end_step: int = 0
    every_n_steps: int = 10
    ramp_start_step: int = 0
    ramp_steps: int = 0
    similarity_mode: str = "nearest"
    decode_mode: str = "tae"
    keep_loaded: bool = False
    reload_each_event: bool = False
    max_reference_images: int = 64
    local_files_only: bool = False
    precision: str = "auto"
    teacher_input_scale: float = 1.0

    @classmethod
    def from_config(cls, config: Any) -> "IdentityAnchorConfig":
        enabled = _config_bool(config, "sapiens2_identity_anchor_enabled", False)
        repo_id = str(_config_value(config, "sapiens2_identity_repo", SAPIENS2_PRETRAIN_1B_REPO)).strip()
        revision = str(
            _config_value(config, "sapiens2_identity_revision", SAPIENS2_PRETRAIN_1B_REVISION)
        ).strip()
        Sapiens2AssetSpec(repo_id=repo_id, revision=revision)
        reference_dir = _config_value(config, "sapiens2_identity_reference_dir", None) or None
        cache_dir = _config_value(config, "sapiens2_identity_cache_dir", None) or None
        reference_map = _parse_path_map(
            _config_value(config, "sapiens2_identity_reference_map", None),
            field_name="sapiens2_identity_reference_map",
        )
        cache_map = _parse_path_map(
            _config_value(config, "sapiens2_identity_cache_map", None),
            field_name="sapiens2_identity_cache_map",
        )
        weight = float(_config_value(config, "sapiens2_identity_weight", 0.05))
        start_step = int(_config_value(config, "sapiens2_identity_start_step", 0))
        end_step = int(_config_value(config, "sapiens2_identity_end_step", 0))
        every_n_steps = int(_config_value(config, "sapiens2_identity_every_n_steps", 10))
        ramp_start_step = int(_config_value(config, "sapiens2_identity_ramp_start_step", 0))
        ramp_steps = int(_config_value(config, "sapiens2_identity_ramp_steps", 0))
        max_reference_images = int(_config_value(config, "sapiens2_identity_max_reference_images", 64))
        similarity_mode = str(
            _config_value(config, "sapiens2_identity_similarity_mode", "nearest")
        ).strip().lower()
        decode_mode = str(_config_value(config, "sapiens2_identity_decode_mode", "tae")).strip().lower()
        precision = str(_config_value(config, "sapiens2_precision", "auto")).strip().lower()
        keep_loaded = _config_bool(config, "sapiens2_identity_keep_loaded", False)
        reload_each_event = _config_bool(config, "sapiens2_identity_reload_each_event", False)
        teacher_input_scale = float(_config_value(config, "sapiens2_identity_teacher_input_scale", 1.0))
        if weight < 0:
            raise ValueError("Sapiens2 identity weight must be non-negative")
        if start_step < 0 or end_step < 0 or ramp_start_step < 0 or ramp_steps < 0:
            raise ValueError("Sapiens2 identity step and ramp values must be non-negative")
        if end_step and end_step < start_step:
            raise ValueError("Sapiens2 identity end step must be zero or greater than the start step")
        if every_n_steps <= 0:
            raise ValueError("Sapiens2 identity cadence must be positive")
        if max_reference_images <= 0:
            raise ValueError("Sapiens2 identity max reference images must be positive")
        if similarity_mode not in {"nearest", "centroid"}:
            raise ValueError("Sapiens2 identity similarity mode must be 'nearest' or 'centroid'")
        if decode_mode not in {"tae", "vae"}:
            raise ValueError("Sapiens2 identity decode mode must be 'tae' or 'vae'")
        if precision not in {"auto", "bf16", "nf4-bnb", "fp8-torchao"}:
            raise ValueError("Sapiens2 precision must be 'auto', 'bf16', 'nf4-bnb', or 'fp8-torchao'")
        if not 0.125 <= teacher_input_scale <= 1.0:
            raise ValueError("Sapiens2 identity teacher input scale must be between 0.125 and 1.0")
        if keep_loaded and reload_each_event:
            raise ValueError("Sapiens2 identity keep-loaded and reload-each-event modes are mutually exclusive")
        if cache_map and not reference_map:
            raise ValueError("sapiens2_identity_cache_map requires sapiens2_identity_reference_map")
        unknown_cache_ids = set(cache_map) - set(reference_map)
        if unknown_cache_ids:
            raise ValueError("sapiens2_identity_cache_map contains backend IDs without reference directories")
        if enabled and reference_dir is None and not reference_map:
            raise ValueError("enabled Sapiens2 identity anchoring requires reference images")
        return cls(
            enabled=enabled,
            repo_id=repo_id,
            revision=revision,
            reference_dir=str(reference_dir) if reference_dir is not None else None,
            cache_dir=str(cache_dir) if cache_dir is not None else None,
            reference_map=reference_map,
            cache_map=cache_map,
            weight=weight,
            start_step=start_step,
            end_step=end_step,
            every_n_steps=every_n_steps,
            ramp_start_step=ramp_start_step,
            ramp_steps=ramp_steps,
            similarity_mode=similarity_mode,
            decode_mode=decode_mode,
            keep_loaded=keep_loaded,
            reload_each_event=reload_each_event,
            max_reference_images=max_reference_images,
            local_files_only=_config_bool(config, "local_files_only", False),
            precision=precision,
            teacher_input_scale=teacher_input_scale,
        )

    def resolved_cache_dir(self) -> Path:
        if self.cache_dir:
            return Path(self.cache_dir).expanduser()
        return Path("~/.cache/simpletuner/sapiens2_identity").expanduser()


@dataclass(frozen=True, slots=True)
class IdentityReferenceTargets:
    targets_by_backend: Mapping[str, torch.Tensor]
    cache_hit_rate: float
    reference_count: int


def _reference_image_paths(reference_dir: str, *, limit: int) -> tuple[Path, ...]:
    root = Path(reference_dir).expanduser()
    if not root.is_dir():
        raise FileNotFoundError("A configured Sapiens2 identity reference directory does not exist")
    paths = tuple(
        path
        for path in sorted(root.iterdir(), key=lambda candidate: candidate.name)
        if path.is_file() and path.suffix.lower() in IDENTITY_IMAGE_EXTENSIONS
    )[:limit]
    if not paths:
        raise FileNotFoundError("A configured Sapiens2 identity reference directory contains no supported images")
    return paths


def _fingerprint_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_reference_image(path: Path) -> torch.Tensor:
    with Image.open(path) as image:
        pixels = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(pixels).permute(2, 0, 1).contiguous().unsqueeze(0)


class IdentityReferencePreflight:
    """Build and verify bounded reference embeddings before the optimizer loop starts."""

    def __init__(
        self,
        *,
        config: IdentityAnchorConfig,
        teacher_manager: Sapiens2TeacherManager,
        accelerator=None,
        image_loader: Callable[[Path], torch.Tensor] = _load_reference_image,
        fingerprint: Callable[[Path], str] = _fingerprint_file,
        heartbeat_callback: Callable[[dict], None] | None = None,
    ) -> None:
        self.config = config
        self.teacher_manager = teacher_manager
        self.accelerator = accelerator
        self.image_loader = image_loader
        self.fingerprint = fingerprint
        self.heartbeat_callback = heartbeat_callback

    def _reference_roots(self) -> dict[str, str]:
        roots = dict(self.config.reference_map or {})
        if self.config.reference_dir:
            roots[IDENTITY_SHARED_BACKEND] = self.config.reference_dir
        return roots

    def _cache_root(self, backend_id: str) -> Path:
        configured = (self.config.cache_map or {}).get(backend_id)
        if configured:
            return Path(configured).expanduser()
        safe_backend = hashlib.sha256(backend_id.encode("utf-8")).hexdigest()[:16]
        return self.config.resolved_cache_dir() / safe_backend

    def prepare(self) -> IdentityReferenceTargets:
        if not self.config.enabled:
            return IdentityReferenceTargets({}, 1.0, 0)
        roots = self._reference_roots()
        if not roots:
            raise ValueError("enabled Sapiens2 identity anchoring requires reference images")
        paths_by_backend = {
            backend_id: _reference_image_paths(reference_dir, limit=self.config.max_reference_images)
            for backend_id, reference_dir in roots.items()
        }
        device = getattr(self.accelerator, "device", torch.device("cuda" if torch.cuda.is_available() else "cpu"))
        teacher = self.teacher_manager.load(
            spec=Sapiens2AssetSpec(self.config.repo_id, self.config.revision),
            device=device,
            local_files_only=self.config.local_files_only,
        )
        targets_by_backend = {}
        total_requests = 0
        total_hits = 0
        try:
            for backend_id in sorted(roots):
                paths = paths_by_backend[backend_id]
                requests = tuple(
                    IdentityTargetRequest(
                        source_fingerprint=self.fingerprint(path),
                        transform={"role": "identity_reference", "selection": "bounded_sorted_v1"},
                        image=self.image_loader(path),
                    )
                    for path in paths
                )
                anchor = IdentityAnchor(
                    cache=AtomicTensorCache(self._cache_root(backend_id)),
                    teacher=teacher,
                    accelerator=self.accelerator,
                    heartbeat_callback=self.heartbeat_callback,
                )
                keys = tuple(anchor.cache_key(request) for request in requests)
                hits = sum(anchor.cache.read(key) is not None for key in keys)
                prepared = anchor.prepare_targets(requests)
                targets_by_backend[backend_id] = torch.cat(
                    [prepared[key.digest] for key in keys], dim=0
                ).detach().requires_grad_(False)
                total_requests += len(requests)
                total_hits += hits
        finally:
            if self.config.reload_each_event:
                self.teacher_manager.unload()
            elif not self.config.keep_loaded:
                self.teacher_manager.offload()
        hit_rate = total_hits / total_requests if total_requests else 1.0
        return IdentityReferenceTargets(targets_by_backend, hit_rate, total_requests)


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
        teacher: Sapiens2PretrainTeacher | None,
        teacher_loader: Callable[[torch.device], Sapiens2PretrainTeacher] | None = None,
        teacher_unloader: Callable[[], None] | None = None,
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


def _prediction_label(foundation) -> str:
    prediction_type = getattr(foundation, "PREDICTION_TYPE", None)
    return str(getattr(prediction_type, "value", prediction_type)).strip().lower()


def _match_rank(values: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    while values.ndim < reference.ndim:
        values = values.unsqueeze(-1)
    return values


def estimate_clean_latents(
    *,
    foundation,
    prepared_batch: Mapping,
    model_output: Mapping,
) -> torch.Tensor:
    prediction = model_output.get("model_prediction")
    noisy_latents = prepared_batch.get("noisy_latents")
    if prediction is None or noisy_latents is None:
        raise ValueError("identity anchoring requires model_prediction and noisy_latents tensors")

    label = _prediction_label(foundation)
    if label == "flow_matching":
        sigmas = prepared_batch.get("sigmas")
        if sigmas is None:
            raise ValueError("flow-matching identity anchoring requires sigmas")
        noiseward_flow = foundation.prediction_to_noiseward_flow(prediction)
        sigmas = _match_rank(sigmas.to(noisy_latents.device, noisy_latents.dtype), noisy_latents)
        return noisy_latents - sigmas * noiseward_flow
    if label == "sample":
        return prediction
    if label not in {"epsilon", "v_prediction"}:
        raise ValueError(f"identity anchoring does not support prediction type {label!r}")

    timesteps = prepared_batch.get("timesteps")
    alphas_cumprod = getattr(getattr(foundation, "noise_schedule", None), "alphas_cumprod", None)
    if timesteps is None or alphas_cumprod is None:
        raise ValueError("diffusion identity anchoring requires scheduler alphas_cumprod and timesteps")
    alpha_squared = alphas_cumprod.to(device=noisy_latents.device, dtype=noisy_latents.dtype)[timesteps.long()]
    alpha = _match_rank(alpha_squared.sqrt(), noisy_latents)
    sigma = _match_rank((1 - alpha_squared).clamp_min(0).sqrt(), noisy_latents)
    if label == "epsilon":
        return (noisy_latents - sigma * prediction) / alpha.clamp_min(torch.finfo(alpha.dtype).eps)
    return alpha * noisy_latents - sigma * prediction


class _StagedLossGradient(torch.autograd.Function):
    """Return a scalar loss value while injecting a precomputed boundary gradient."""

    @staticmethod
    def forward(ctx, boundary: torch.Tensor, boundary_gradient: torch.Tensor, loss_value: torch.Tensor):
        ctx.save_for_backward(boundary_gradient)
        return loss_value.detach().clone()

    @staticmethod
    def backward(ctx, upstream_gradient: torch.Tensor):
        (boundary_gradient,) = ctx.saved_tensors
        return boundary_gradient * upstream_gradient, None, None


def stage_loss_gradient_at_tensor(loss: torch.Tensor, boundary: torch.Tensor) -> torch.Tensor:
    """Split first-order reverse-mode differentiation at an intermediate tensor."""

    if loss.ndim != 0:
        raise ValueError("staged loss must be a scalar tensor")
    if not boundary.requires_grad:
        raise ValueError("staged loss boundary must require gradients")
    (boundary_gradient,) = torch.autograd.grad(loss, boundary, create_graph=False, retain_graph=False)
    return _StagedLossGradient.apply(boundary, boundary_gradient.detach(), loss.detach())


def _freeze_module(module) -> None:
    if hasattr(module, "eval"):
        module.eval()
    if hasattr(module, "requires_grad_"):
        module.requires_grad_(False)
    nested_model = getattr(module, "model", None)
    if nested_model is not None and nested_model is not module:
        if hasattr(nested_model, "eval"):
            nested_model.eval()
        if hasattr(nested_model, "requires_grad_"):
            nested_model.requires_grad_(False)


def decode_clean_latents(
    *,
    foundation,
    clean_latents: torch.Tensor,
    decode_mode: str,
) -> torch.Tensor:
    if decode_mode == "tae":
        decoder = foundation.get_validation_preview_decoder()
        if decoder is None:
            raise ValueError("identity anchoring requested TAE decode but no TAE decoder is available")
        _freeze_module(decoder)
        preprocessed = foundation.pre_latent_decode(clean_latents)
        preprocessed = preprocessed.to(device=decoder.device, dtype=decoder.dtype)
        differentiable_decode = getattr(decoder, "decode_differentiable", None)
        if not callable(differentiable_decode):
            raise TypeError("identity anchoring requires a TAE decoder with decode_differentiable()")
        decoded = differentiable_decode(preprocessed)
    elif decode_mode == "vae":
        vae = foundation.get_vae()
        if vae is None:
            raise ValueError("identity anchoring requested VAE decode but no VAE is available")
        _freeze_module(vae)
        try:
            vae_parameter = next(vae.parameters())
        except StopIteration:
            vae_parameter = None
        target_device = getattr(getattr(foundation, "accelerator", None), "device", clean_latents.device)
        target_dtype = vae_parameter.dtype if vae_parameter is not None else clean_latents.dtype
        denormalized = foundation.denormalize_latents_for_preview(clean_latents)
        preprocessed = foundation.pre_latent_decode(denormalized).to(
            device=target_device,
            dtype=target_dtype,
        )
        output = vae.decode(preprocessed)
        decoded = output.sample if hasattr(output, "sample") else output[0]
        decoded = (decoded.clamp(-1, 1) + 1) / 2
    else:
        raise ValueError("identity anchor decode_mode must be 'vae' or 'tae'")

    decoded = foundation._ensure_video_format(decoded)
    if decoded.ndim == 5:
        if decoded.shape[1] != 1:
            raise ValueError("identity anchoring currently requires one decoded image frame per sample")
        decoded = decoded[:, 0]
    if decoded.ndim != 4 or decoded.shape[1] != 3:
        raise ValueError("identity anchor decoder must produce BCHW RGB images")
    return decoded


def _pool_identity_features(features: torch.Tensor) -> torch.Tensor:
    if features.ndim == 5:
        pooled = features.mean(dim=(1, 3, 4))
    elif features.ndim == 4:
        pooled = features.mean(dim=(-2, -1))
    elif features.ndim == 3:
        pooled = features.mean(dim=1)
    elif features.ndim == 2:
        pooled = features
    elif features.ndim == 1:
        pooled = features.unsqueeze(0)
    else:
        raise ValueError(f"unsupported Sapiens2 identity feature shape: {tuple(features.shape)}")
    return F.normalize(pooled.float(), dim=-1, eps=1e-8)


class IdentityAnchorRegularizer:
    """Periodic decoded-x0 identity loss against cached Sapiens2 features."""

    def __init__(
        self,
        *,
        teacher: Sapiens2PretrainTeacher | None,
        teacher_loader: Callable[[torch.device], Sapiens2PretrainTeacher] | None = None,
        teacher_unloader: Callable[[], None] | None = None,
        enabled: bool = False,
        weight: float = 0.05,
        every_n_steps: int = 10,
        start_step: int = 0,
        end_step: int = 0,
        ramp_start_step: int = 0,
        ramp_steps: int = 0,
        decode_mode: str = "vae",
        similarity_mode: str = "nearest",
        keep_loaded: bool = False,
        reload_each_event: bool = False,
        teacher_input_scale: float = 1.0,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        if weight < 0:
            raise ValueError("identity anchor weight must be non-negative")
        if ramp_start_step < 0 or ramp_steps < 0:
            raise ValueError("identity anchor ramp values must be non-negative")
        if start_step < 0 or end_step < 0 or (end_step and end_step < start_step):
            raise ValueError("identity anchor start/end steps are invalid")
        if decode_mode not in {"vae", "tae"}:
            raise ValueError("identity anchor decode_mode must be 'vae' or 'tae'")
        if similarity_mode not in {"nearest", "centroid"}:
            raise ValueError("identity anchor similarity_mode must be 'nearest' or 'centroid'")
        if keep_loaded and reload_each_event:
            raise ValueError("identity anchor keep-loaded and reload-each-event modes are mutually exclusive")
        if reload_each_event and (teacher_loader is None or teacher_unloader is None):
            raise ValueError("identity anchor reload-each-event mode requires teacher load and unload callbacks")
        if teacher is None and not reload_each_event:
            raise ValueError("identity anchor requires a teacher unless reload-each-event mode is enabled")
        if not 0.125 <= float(teacher_input_scale) <= 1.0:
            raise ValueError("identity anchor teacher input scale must be between 0.125 and 1.0")
        self.teacher = teacher
        self.enabled = bool(enabled and weight > 0)
        self.weight = float(weight)
        self.every_n_steps = int(every_n_steps)
        self.start_step = int(start_step)
        self.end_step = int(end_step)
        self.ramp_start_step = int(ramp_start_step)
        self.ramp_steps = int(ramp_steps)
        self.decode_mode = decode_mode
        self.similarity_mode = similarity_mode
        self.keep_loaded = bool(keep_loaded)
        self.reload_each_event = bool(reload_each_event)
        self.teacher_loader = teacher_loader
        self.teacher_unloader = teacher_unloader
        self.teacher_input_scale = float(teacher_input_scale)
        self.clock = clock
        if self.teacher is not None:
            self.teacher.model.eval().requires_grad_(False)
        task = PeriodicAuxiliary(
            name="sapiens2_identity",
            every_n_steps=every_n_steps,
            priority=SAPIENS2_IDENTITY_PRIORITY,
            enabled=self.enabled,
        )
        self.schedule = AuxiliarySchedule([task])

    def _effective_weight(self, optimizer_step: int) -> float:
        if self.ramp_steps <= 0:
            return self.weight
        progress = (optimizer_step - self.ramp_start_step) / self.ramp_steps
        return self.weight * min(1.0, max(0.0, progress))

    def state_dict(self) -> dict:
        return {"schema_version": 1, "schedule": self.schedule.state_dict()}

    def load_state_dict(self, state: Mapping) -> None:
        if not isinstance(state, Mapping) or state.get("schema_version") != 1:
            raise ValueError("unsupported identity anchor state schema")
        self.schedule.load_state_dict(state.get("schedule"))

    @staticmethod
    def _batch_backend_ids(value: Any, batch_size: int) -> list[str] | None:
        if value is None:
            return None
        if isinstance(value, str):
            return [value] * batch_size
        if torch.is_tensor(value):
            value = value.detach().cpu().tolist()
        if isinstance(value, Sequence):
            resolved = [str(item) for item in value]
            if len(resolved) == 1:
                return resolved * batch_size
            if len(resolved) != batch_size:
                raise ValueError("identity anchor backend IDs must match the decoded batch size")
            return resolved
        return [str(value)] * batch_size

    def _selected_similarities(
        self,
        predicted: torch.Tensor,
        references: torch.Tensor,
    ) -> torch.Tensor:
        references = _pool_identity_features(references).detach().to(predicted.device, predicted.dtype)
        if references.shape[-1] != predicted.shape[-1]:
            raise ValueError("cached identity target feature width does not match Sapiens2 teacher output")
        if self.similarity_mode == "centroid":
            centroid = F.normalize(references.mean(dim=0, keepdim=True), dim=-1, eps=1e-8)
            return (predicted * centroid).sum(dim=-1)
        return (predicted @ references.transpose(0, 1)).max(dim=1).values

    def _identity_raw_loss(
        self,
        predicted: torch.Tensor,
        targets: torch.Tensor | Sequence[torch.Tensor] | Mapping[str, torch.Tensor],
        prepared_batch: Mapping,
    ) -> tuple[torch.Tensor, int]:
        if isinstance(targets, Mapping):
            backend_ids = self._batch_backend_ids(prepared_batch.get("data_backend_id"), predicted.shape[0])
            if backend_ids is None:
                if IDENTITY_SHARED_BACKEND not in targets:
                    raise RuntimeError("per-backend identity targets require data_backend_id in the training batch")
                selected = self._selected_similarities(predicted, targets[IDENTITY_SHARED_BACKEND])
                return (1 - selected).mean(), 1
            losses = []
            used = set()
            for backend_id in sorted(set(backend_ids)):
                references = targets.get(backend_id, targets.get(IDENTITY_SHARED_BACKEND))
                if references is None:
                    raise RuntimeError(f"no cached Sapiens2 identity references for backend {backend_id!r}")
                indices = [index for index, candidate in enumerate(backend_ids) if candidate == backend_id]
                similarities = self._selected_similarities(predicted[indices], references)
                losses.append((1 - similarities).sum())
                used.add(backend_id)
            return torch.stack(losses).sum() / predicted.shape[0], len(used)
        if isinstance(targets, (list, tuple)):
            targets = torch.cat([_pool_identity_features(target) for target in targets], dim=0)
        similarities = self._selected_similarities(predicted, targets)
        return (1 - similarities).mean(), 1

    def _offload_after_backward(self, images: torch.Tensor) -> None:
        if self.keep_loaded:
            return

        def offload(gradient):
            self.release_teacher()
            return gradient

        if images.requires_grad:
            images.register_hook(offload)
        else:
            self.release_teacher()

    def release_teacher(self) -> None:
        if self.teacher is None:
            return
        if self.reload_each_event:
            self.teacher_unloader()
            self.teacher = None
        else:
            self.teacher.offload()

    def _teacher_for_event(self, device: torch.device) -> Sapiens2PretrainTeacher:
        if self.reload_each_event:
            self.teacher = self.teacher_loader(device)
            self.teacher.model.eval().requires_grad_(False)
        if self.teacher is None:
            raise RuntimeError("Sapiens2 identity teacher is unavailable")
        return self.teacher.to(device)

    def compute_loss(
        self,
        *,
        foundation,
        model_output: Mapping,
        prepared_batch: Mapping,
        global_step: int,
        optimizer_step_boundary: bool,
        event_due: bool | None = None,
    ) -> tuple[torch.Tensor | None, dict[str, float]]:
        optimizer_step = int(global_step) + 1
        within_window = optimizer_step >= self.start_step and (
            self.end_step == 0 or optimizer_step <= self.end_step
        )
        if event_due is None:
            due = self.schedule.due(
                optimizer_step,
                optimizer_step_completed=bool(optimizer_step_boundary and within_window),
            )
        else:
            due = (True,) if bool(event_due and optimizer_step_boundary and within_window) else ()
        if not due:
            return None, {
                "sapiens2_identity/running": 0.0,
                "sapiens2_identity/optimizer_step": float(optimizer_step),
            }

        targets = prepared_batch.get("sapiens2_identity_targets")
        if targets is None or (isinstance(targets, (list, tuple)) and not targets):
            raise RuntimeError("identity anchor step requires cached Sapiens2 identity targets")

        clean_latents = estimate_clean_latents(
            foundation=foundation,
            prepared_batch=prepared_batch,
            model_output=model_output,
        )
        decode_started = self.clock()
        images = decode_clean_latents(
            foundation=foundation,
            clean_latents=clean_latents,
            decode_mode=self.decode_mode,
        )
        decode_seconds = max(0.0, self.clock() - decode_started)

        teacher = self._teacher_for_event(images.device)
        teacher_started = self.clock()
        try:
            saved_tensor_context = (
                torch.autograd.graph.save_on_cpu(pin_memory=False) if images.device.type == "cuda" else nullcontext()
            )
            with saved_tensor_context:
                predicted_features = _pool_identity_features(
                    teacher.features(images, input_scale=self.teacher_input_scale)
                )
            teacher_seconds = max(0.0, self.clock() - teacher_started)
            raw_loss, backend_count = self._identity_raw_loss(predicted_features, targets, prepared_batch)
        except BaseException:
            if not self.keep_loaded:
                self.release_teacher()
            raise
        effective_weight = self._effective_weight(optimizer_step)
        identity_loss = raw_loss * effective_weight
        if not torch.isfinite(identity_loss):
            if not self.keep_loaded:
                self.release_teacher()
            raise FloatingPointError("Sapiens2 identity loss is non-finite")
        self._offload_after_backward(images)

        allocated_mb = reserved_mb = 0.0
        if images.device.type == "cuda" and torch.cuda.is_available():
            allocated_mb = float(torch.cuda.max_memory_allocated(images.device) / (1024 * 1024))
            reserved_mb = float(torch.cuda.max_memory_reserved(images.device) / (1024 * 1024))
        metrics = {
            "sapiens2_identity/running": 1.0,
            "sapiens2_identity/optimizer_step": float(optimizer_step),
            "sapiens2_identity/loss": float(identity_loss.detach()),
            "sapiens2_identity/raw_loss": float(raw_loss.detach()),
            "sapiens2_identity/weight": effective_weight,
            "sapiens2_identity/teacher_seconds": teacher_seconds,
            "sapiens2_identity/decode_seconds": decode_seconds,
            "sapiens2_identity/cache_hit_rate": float(
                prepared_batch.get("sapiens2_identity_cache_hit_rate", 1.0)
            ),
            "sapiens2_identity/reference_backend_count": float(backend_count),
            "sapiens2_identity/peak_allocated_mb": allocated_mb,
            "sapiens2_identity/peak_reserved_mb": reserved_mb,
        }
        prediction = model_output.get("model_prediction")
        if prediction is None:
            raise ValueError("identity anchoring requires model_prediction for staged backward")
        identity_loss = stage_loss_gradient_at_tensor(identity_loss, prediction)
        return identity_loss, metrics

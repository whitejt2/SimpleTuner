"""Precomputed Sapiens2 identity targets for decoded-x0 regularization."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

import torch
import torch.nn.functional as F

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


def _freeze_module(module) -> None:
    if hasattr(module, "eval"):
        module.eval()
    if hasattr(module, "requires_grad_"):
        module.requires_grad_(False)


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
        decoded = decoder.decode(preprocessed)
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
        teacher: Sapiens2PretrainTeacher,
        enabled: bool = False,
        weight: float = 0.05,
        every_n_steps: int = 10,
        ramp_start_step: int = 0,
        ramp_steps: int = 0,
        decode_mode: str = "vae",
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        if weight < 0:
            raise ValueError("identity anchor weight must be non-negative")
        if ramp_start_step < 0 or ramp_steps < 0:
            raise ValueError("identity anchor ramp values must be non-negative")
        if decode_mode not in {"vae", "tae"}:
            raise ValueError("identity anchor decode_mode must be 'vae' or 'tae'")
        self.teacher = teacher
        self.enabled = bool(enabled and weight > 0)
        self.weight = float(weight)
        self.ramp_start_step = int(ramp_start_step)
        self.ramp_steps = int(ramp_steps)
        self.decode_mode = decode_mode
        self.clock = clock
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

    def compute_loss(
        self,
        *,
        foundation,
        model_output: Mapping,
        prepared_batch: Mapping,
        global_step: int,
        optimizer_step_boundary: bool,
    ) -> tuple[torch.Tensor | None, dict[str, float]]:
        optimizer_step = int(global_step) + 1
        due = self.schedule.due(
            optimizer_step,
            optimizer_step_completed=bool(optimizer_step_boundary),
        )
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

        self.teacher.to(images.device)
        teacher_started = self.clock()
        predicted_features = _pool_identity_features(self.teacher.features(images))
        teacher_seconds = max(0.0, self.clock() - teacher_started)
        if isinstance(targets, (list, tuple)):
            target_features = torch.cat([_pool_identity_features(target) for target in targets], dim=0)
        else:
            target_features = _pool_identity_features(targets)
        target_features = target_features.detach().to(predicted_features.device, predicted_features.dtype)
        if target_features.shape[-1] != predicted_features.shape[-1]:
            raise ValueError("cached identity target feature width does not match Sapiens2 teacher output")

        similarities = predicted_features @ target_features.transpose(0, 1)
        raw_loss = (1 - similarities.max(dim=1).values).mean()
        effective_weight = self._effective_weight(optimizer_step)
        identity_loss = raw_loss * effective_weight
        if not torch.isfinite(identity_loss):
            raise FloatingPointError("Sapiens2 identity loss is non-finite")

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
            "sapiens2_identity/peak_allocated_mb": allocated_mb,
            "sapiens2_identity/peak_reserved_mb": reserved_mb,
        }
        return identity_loss, metrics

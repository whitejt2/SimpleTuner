"""Deterministic post-optimizer noise for trainable LoRA adapter weights."""

from __future__ import annotations

import fnmatch
import hashlib
import json
import math
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

import torch


NamedParameter = tuple[str, torch.nn.Parameter]
_LORA_NAME_MARKERS = ("lora_", "lora_magnitude_vector")


def _boolean(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _config_value(config: Any, canonical: str, legacy: str | None, default: Any) -> Any:
    if config is None:
        return default
    if isinstance(config, dict):
        values = config
    else:
        values = vars(config) if hasattr(config, "__dict__") else {}
    value = values.get(canonical)
    if value is None and legacy:
        value = values.get(legacy)
    return default if value is None else value


def _parse_exclusions(value: Any) -> tuple[str, ...]:
    if value in (None, "", [], (), "None"):
        return ()
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return ()
        if stripped.startswith("["):
            try:
                value = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError("lora_weight_noise_exclusions must be JSON or comma-separated patterns") from exc
        else:
            value = stripped.split(",")
    if not isinstance(value, (list, tuple, set)):
        raise ValueError("lora_weight_noise_exclusions must be JSON or comma-separated patterns")
    return tuple(pattern for item in value if (pattern := str(item).strip()))


@dataclass(frozen=True)
class WeightNoiseConfig:
    """Validated scheduling and random-number settings for LoRA weight noise."""

    enabled: bool = False
    mode: str = "relative"
    sigma: float = 0.0125
    sigma_end: float | None = None
    schedule: str = "constant"
    start_step: int = 1
    end_step: int | None = None
    exclusions: tuple[str, ...] = ()
    seed: int = 0
    log_every: int = 1
    max_train_steps: int | None = None

    def __post_init__(self) -> None:
        mode = str(self.mode or "relative").strip().lower()
        schedule = str(self.schedule or "constant").strip().lower()
        sigma = float(self.sigma)
        sigma_end = sigma if self.sigma_end is None else float(self.sigma_end)
        start_step = int(self.start_step)
        end_step = None if self.end_step in (None, 0, "0", "") else int(self.end_step)
        max_train_steps = (
            None if self.max_train_steps in (None, 0, "0", "") else int(self.max_train_steps)
        )
        log_every = int(self.log_every)

        if mode not in {"absolute", "relative"}:
            raise ValueError("lora_weight_noise_mode must be 'absolute' or 'relative'")
        if schedule not in {"constant", "linear", "cosine"}:
            raise ValueError("lora_weight_noise_schedule must be 'constant', 'linear', or 'cosine'")
        if not math.isfinite(sigma) or sigma < 0:
            raise ValueError("lora_weight_noise_sigma must be finite and non-negative")
        if not math.isfinite(sigma_end) or sigma_end < 0:
            raise ValueError("lora_weight_noise_sigma_end must be finite and non-negative")
        if start_step < 0:
            raise ValueError("lora_weight_noise_start_step must be non-negative")
        if end_step is not None and end_step < start_step:
            raise ValueError("lora_weight_noise_end_step must be zero or at least the start step")
        if log_every < 0:
            raise ValueError("lora_weight_noise_log_every must be non-negative")

        object.__setattr__(self, "enabled", _boolean(self.enabled))
        object.__setattr__(self, "mode", mode)
        object.__setattr__(self, "schedule", schedule)
        object.__setattr__(self, "sigma", sigma)
        object.__setattr__(self, "sigma_end", sigma_end)
        object.__setattr__(self, "start_step", start_step)
        object.__setattr__(self, "end_step", end_step)
        object.__setattr__(self, "exclusions", _parse_exclusions(self.exclusions))
        object.__setattr__(self, "seed", int(self.seed))
        object.__setattr__(self, "log_every", log_every)
        object.__setattr__(self, "max_train_steps", max_train_steps)

    @classmethod
    def from_config(cls, config: Any) -> "WeightNoiseConfig":
        explicit_seed = _config_value(config, "lora_weight_noise_seed", "weight_noise_seed", None)
        if explicit_seed is None:
            explicit_seed = _config_value(config, "seed", None, 0)
        return cls(
            enabled=_config_value(config, "lora_weight_noise_enabled", "weight_noise_enabled", False),
            mode=_config_value(config, "lora_weight_noise_mode", "weight_noise_mode", "relative"),
            sigma=_config_value(config, "lora_weight_noise_sigma", "weight_noise_sigma", 0.0125),
            sigma_end=_config_value(config, "lora_weight_noise_sigma_end", "weight_noise_sigma_end", None),
            schedule=_config_value(config, "lora_weight_noise_schedule", "weight_noise_schedule", "constant"),
            start_step=_config_value(config, "lora_weight_noise_start_step", "weight_noise_start_step", 1),
            end_step=_config_value(config, "lora_weight_noise_end_step", "weight_noise_end_step", None),
            exclusions=_config_value(config, "lora_weight_noise_exclusions", "weight_noise_exclusions", ()),
            seed=explicit_seed,
            log_every=_config_value(config, "lora_weight_noise_log_every", "weight_noise_log_every", 1),
            max_train_steps=_config_value(config, "max_train_steps", None, None),
        )

    def sigma_at(self, step: int) -> float | None:
        """Return the configured base sigma for a completed optimizer step."""
        step = int(step)
        if not self.enabled or step < self.start_step:
            return None
        if self.end_step is not None and step > self.end_step:
            return None
        if self.schedule == "constant":
            return self.sigma

        horizon = self.end_step or self.max_train_steps
        if horizon is None or horizon <= self.start_step:
            return self.sigma
        progress = min(1.0, max(0.0, (step - self.start_step) / (horizon - self.start_step)))
        if self.schedule == "cosine":
            progress = 0.5 - 0.5 * math.cos(math.pi * progress)
        return self.sigma + (float(self.sigma_end) - self.sigma) * progress

    def should_log(self, step: int) -> bool:
        return self.log_every > 0 and int(step) % self.log_every == 0


def validate_weight_noise_configuration(config: Any) -> WeightNoiseConfig:
    """Validate the feature before model loading or the first optimizer step."""
    settings = WeightNoiseConfig.from_config(config)
    if settings.enabled and _config_value(config, "model_type", None, None) != "lora":
        raise ValueError("LoRA weight noise requires model_type='lora'")
    if (
        settings.enabled
        and _boolean(_config_value(config, "fsdp_enable", None, False))
        and str(_config_value(config, "fsdp_version", None, 2)) == "2"
    ):
        raise ValueError("LoRA weight noise is not supported with FSDP2")
    return settings


def _is_excluded(name: str, exclusions: Sequence[str]) -> bool:
    return any(
        fnmatch.fnmatchcase(name, pattern)
        or (not any(char in pattern for char in "*?[") and pattern in name)
        for pattern in exclusions
    )


def select_adapter_parameters(
    named_parameters: Iterable[NamedParameter],
    *,
    exclusions: Sequence[str] = (),
    all_trainable_are_adapters: bool = False,
) -> list[NamedParameter]:
    """Select unique trainable adapter tensors without touching base-model weights."""
    selected: list[NamedParameter] = []
    seen: set[int] = set()
    for raw_name, parameter in named_parameters:
        name = str(raw_name)
        if not isinstance(parameter, torch.nn.Parameter) or not parameter.requires_grad:
            continue
        if not all_trainable_are_adapters and not any(marker in name for marker in _LORA_NAME_MARKERS):
            continue
        if _is_excluded(name, exclusions) or id(parameter) in seen:
            continue
        seen.add(id(parameter))
        selected.append((name, parameter))
    return sorted(selected, key=lambda item: item[0])


def _parameter_seed(base_seed: int, step: int, name: str) -> int:
    digest = hashlib.blake2b(f"{int(base_seed)}:{int(step)}:{name}".encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") & ((1 << 63) - 1)


class WeightNoiseInjector:
    """Apply stateless, step-keyed Gaussian perturbations after optimizer updates."""

    def __init__(self, config: WeightNoiseConfig):
        self.config = config
        self._last_applied_step: int | None = None

    def inject(
        self,
        named_parameters: Iterable[NamedParameter],
        *,
        step: int,
        resume_step: int = 0,
    ) -> dict[str, float]:
        step = int(step)
        if step <= int(resume_step) or step == self._last_applied_step:
            return {}
        base_sigma = self.config.sigma_at(step)
        if base_sigma is None or base_sigma <= 0:
            return {}

        do_log = self.config.should_log(step)
        device_stats: dict[torch.device, torch.Tensor] = {}

        with torch.no_grad():
            for name, parameter in named_parameters:
                sigma = self._sigma_for(parameter, base_sigma)
                active = torch.isfinite(sigma) & sigma.gt(0)
                safe_sigma = torch.where(active, sigma, torch.zeros_like(sigma))
                generator = torch.Generator(device=parameter.device)
                generator.manual_seed(_parameter_seed(self.config.seed, step, name))
                noise = torch.randn(
                    parameter.shape,
                    generator=generator,
                    device=parameter.device,
                    dtype=torch.float32,
                ).to(dtype=parameter.dtype)
                noise.mul_(safe_sigma)
                parameter.add_(noise)
                if do_log:
                    stats = torch.stack(
                        (
                            noise.detach().float().square().sum(),
                            safe_sigma.detach().float(),
                            active.detach().float(),
                            active.detach().float() * parameter.numel(),
                        )
                    )
                    if parameter.device in device_stats:
                        device_stats[parameter.device].add_(stats)
                    else:
                        device_stats[parameter.device] = stats

        self._last_applied_step = step
        if not do_log:
            return {}
        noise_sq = sigma_sum = tensor_count = parameter_count = 0.0
        for stats in device_stats.values():
            device_noise_sq, device_sigma_sum, device_tensor_count, device_parameter_count = (
                stats.detach().cpu().tolist()
            )
            noise_sq += device_noise_sq
            sigma_sum += device_sigma_sum
            tensor_count += device_tensor_count
            parameter_count += device_parameter_count
        if tensor_count == 0:
            return {}
        return {
            "regularization/weight_noise_norm": math.sqrt(noise_sq),
            "regularization/weight_noise_sigma": float(base_sigma),
            "regularization/weight_noise_sigma_mean": sigma_sum / tensor_count,
            "regularization/weight_noise_tensor_count": float(tensor_count),
            "regularization/weight_noise_param_count": float(parameter_count),
        }

    def _sigma_for(self, parameter: torch.nn.Parameter, base_sigma: float) -> torch.Tensor:
        if self.config.mode == "absolute":
            return torch.full((), float(base_sigma), device=parameter.device, dtype=torch.float32)
        return parameter.detach().float().square().mean().sqrt().mul(float(base_sigma))

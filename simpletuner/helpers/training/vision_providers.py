"""Vision-teacher provider contracts shared by representation-alignment losses."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Protocol, runtime_checkable

import torch


_DINO_ALIASES = {
    "dino_v2_g": "dinov2_vitg14",
    "dinov2_g": "dinov2_vitg14",
    "dinov2-vitg14": "dinov2_vitg14",
    "dino_v2_s": "dinov2_vits14",
    "dinov2_s": "dinov2_vits14",
    "dinov2-vits14": "dinov2_vits14",
    "dinov2-vitb14": "dinov2_vitb14",
    "dinov2-vitl14": "dinov2_vitl14",
}
_DINO_MODELS = {
    "dinov2_vits14",
    "dinov2_vitb14",
    "dinov2_vitl14",
    "dinov2_vitg14",
}
_QWEN_ALIASES = {
    "qwen3_vl": "Qwen/Qwen3-VL-4B-Instruct",
    "qwen3-vl": "Qwen/Qwen3-VL-4B-Instruct",
    "qwen3_vl_4b": "Qwen/Qwen3-VL-4B-Instruct",
    "qwen3-vl-4b": "Qwen/Qwen3-VL-4B-Instruct",
    "qwen2.5_vl": "Qwen/Qwen2.5-VL-7B-Instruct",
    "qwen2.5-vl": "Qwen/Qwen2.5-VL-7B-Instruct",
    "qwen2.5_vl_7b": "Qwen/Qwen2.5-VL-7B-Instruct",
    "qwen2.5-vl-7b": "Qwen/Qwen2.5-VL-7B-Instruct",
}
_QWEN_MODELS = frozenset(_QWEN_ALIASES.values())
_RADIO_MODELS = {"c-radio_v4-h"}
_RADIO_ADAPTORS = {"backbone", "siglip2-g", "dino_v3", "sam3"}
_RADIO_OPTIONS = {"adaptor", "revision"}


@dataclass(frozen=True)
class VisionProviderSpec:
    """Immutable description of one frozen vision teacher."""

    provider: str
    model: str
    adaptor: str | None = None
    revision: str | None = None

    @classmethod
    def parse(cls, value: str | None) -> "VisionProviderSpec":
        raw = str(value or "").strip()
        if not raw:
            return cls(provider="dino", model="dinov2_vitg14")

        if ":" in raw:
            return cls._parse_uri(raw)

        normalized = raw.lower()
        dino_model = _DINO_ALIASES.get(normalized, normalized)
        if dino_model in _DINO_MODELS:
            return cls(provider="dino", model=dino_model)

        qwen_model = _QWEN_ALIASES.get(normalized)
        if qwen_model is None:
            qwen_model = next((model for model in _QWEN_MODELS if model.lower() == normalized), None)
        if qwen_model is not None:
            return cls(provider="qwen-vl", model=qwen_model)

        raise ValueError(f"Unknown vision provider or model: {raw!r}.")

    @classmethod
    def _parse_uri(cls, raw: str) -> "VisionProviderSpec":
        parts = raw.split(":")
        if any(not part.strip() for part in parts):
            raise ValueError(f"Malformed vision provider URI: {raw!r}.")

        provider = parts[0].strip().lower()
        if provider != "radio":
            raise ValueError(f"Unknown vision provider {provider!r}.")
        if len(parts) < 2:
            raise ValueError(f"RADIO provider URI is missing its model: {raw!r}.")

        model = parts[1].strip().lower()
        if model not in _RADIO_MODELS:
            raise ValueError(f"Unsupported RADIO model {model!r}.")

        options: dict[str, str] = {}
        for part in parts[2:]:
            if "=" not in part:
                raise ValueError(f"Malformed RADIO option {part!r}.")
            key, option_value = (item.strip() for item in part.split("=", 1))
            key = key.lower()
            if not key or not option_value:
                raise ValueError(f"Malformed RADIO option {part!r}.")
            if key not in _RADIO_OPTIONS:
                raise ValueError(f"Unknown RADIO option {key!r}.")
            if key in options:
                raise ValueError(f"Duplicate RADIO option {key!r}.")
            options[key] = option_value

        adaptor = options.get("adaptor", "backbone").lower()
        if adaptor not in _RADIO_ADAPTORS:
            raise ValueError(f"Unsupported RADIO adaptor {adaptor!r}.")

        return cls(
            provider="radio",
            model=model,
            adaptor=adaptor,
            revision=options.get("revision"),
        )

    def __str__(self) -> str:
        if self.provider != "radio":
            return self.model

        value = f"radio:{self.model}:adaptor={self.adaptor or 'backbone'}"
        if self.revision:
            value += f":revision={self.revision}"
        return value


@runtime_checkable
class VisionProvider(Protocol):
    """Runtime contract for frozen vision teachers."""

    spec: VisionProviderSpec
    hidden_size: int
    image_size: int
    dtype: torch.dtype

    def load(self) -> "VisionProvider": ...

    def preprocess(self, images: torch.Tensor) -> torch.Tensor: ...

    def forward_features(self, images: torch.Tensor) -> torch.Tensor: ...

    def close(self) -> None: ...


ProviderFactory = Callable[..., VisionProvider]


class VisionProviderRegistry:
    """Maps provider names to constructors without embedding provider branches in CREPA."""

    def __init__(self) -> None:
        self._factories: dict[str, ProviderFactory] = {}

    def register(self, name: str, factory: ProviderFactory) -> None:
        normalized = name.strip().lower()
        if normalized in self._factories:
            raise ValueError(f"Vision provider {normalized!r} is already registered.")
        self._factories[normalized] = factory

    def create(
        self,
        spec: VisionProviderSpec | str | None,
        *,
        device: torch.device | str,
        dtype: torch.dtype,
        image_size: int,
        loader: Callable[..., Any] | None = None,
    ) -> VisionProvider:
        parsed = spec if isinstance(spec, VisionProviderSpec) else VisionProviderSpec.parse(spec)
        factory = self._factories.get(parsed.provider)
        if factory is None:
            raise ValueError(f"Unknown vision provider {parsed.provider!r}.")
        provider = factory(
            parsed,
            device=device,
            dtype=dtype,
            image_size=image_size,
            loader=loader,
        )
        if not isinstance(provider, VisionProvider):
            raise TypeError(f"Provider factory {parsed.provider!r} did not satisfy VisionProvider.")
        return provider


def validate_token_features(features: torch.Tensor, *, source: str) -> torch.Tensor:
    """Normalize explicit provider output to ``[batch, tokens, channels]``."""

    if not torch.is_tensor(features):
        raise TypeError(f"{source} returned {type(features).__name__}, expected a tensor.")
    if features.ndim == 2:
        features = features.unsqueeze(1)
    elif features.ndim == 4:
        features = features.flatten(2).transpose(1, 2)
    elif features.ndim != 3:
        raise ValueError(
            f"{source} returned shape {tuple(features.shape)}; expected [B,C], [B,T,C], or [B,C,H,W]."
        )
    if features.shape[0] < 1 or features.shape[1] < 1 or features.shape[2] < 1:
        raise ValueError(f"{source} returned empty batch, tokens, or channels: {tuple(features.shape)}.")
    return features

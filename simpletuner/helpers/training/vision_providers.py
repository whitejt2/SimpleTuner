"""Vision-teacher provider contracts shared by representation-alignment losses."""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Any, Callable, Protocol, runtime_checkable

import torch
import torch.nn.functional as F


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

CRADIO_H_REPOSITORY = "nvidia/C-RADIOv4-H"
DEFAULT_CRADIO_H_REVISION = "0057b339059c0b9e1b4ba996f975410ebbfdfcc8"
_CRADIO_RAW_CHECKPOINT = "c-radio_v4-h_half.pth.tar"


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


class DinoVisionProvider:
    """Adapter for the existing DINOv2 Torch Hub teacher behavior."""

    def __init__(
        self,
        spec: VisionProviderSpec,
        *,
        device: torch.device | str,
        dtype: torch.dtype,
        image_size: int,
        loader: Callable[..., Any] | None = None,
    ) -> None:
        self.spec = spec
        self.device = torch.device(device)
        self.dtype = torch.float32
        self.image_size = int(image_size)
        self.hidden_size: int | None = None
        self.model: torch.nn.Module | None = None
        self._loader = loader

    def load(self) -> "DinoVisionProvider":
        if self.model is not None:
            return self
        if self._loader is None:
            model = torch.hub.load("facebookresearch/dinov2", self.spec.model)
        else:
            model = self._loader(self.spec)
        self.model = model.eval().requires_grad_(False).to(device=self.device, dtype=self.dtype)
        with torch.inference_mode():
            sample = self.preprocess(torch.zeros(1, 3, self.image_size, self.image_size))
            self.hidden_size = int(self.forward_features(sample).shape[-1])
        return self

    def preprocess(self, images: torch.Tensor) -> torch.Tensor:
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError(f"DINO expected RGB images shaped [B,3,H,W], got {tuple(images.shape)}.")
        images = F.interpolate(
            images.detach().float().clamp(0, 1),
            size=(self.image_size, self.image_size),
            mode="bilinear",
            align_corners=False,
        ).to(device=self.device, dtype=self.dtype)
        mean = torch.tensor([0.485, 0.456, 0.406], device=self.device, dtype=self.dtype).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=self.device, dtype=self.dtype).view(1, 3, 1, 1)
        return (images - mean) / std

    def forward_features(self, images: torch.Tensor) -> torch.Tensor:
        if self.model is None:
            raise RuntimeError("DINO provider must be loaded before extracting features.")
        with torch.inference_mode():
            output = self.model(images.to(device=self.device, dtype=self.dtype))
        if isinstance(output, dict):
            if "x_norm_patchtokens" in output:
                features = output["x_norm_patchtokens"]
            elif "x_norm_clstoken" in output:
                features = output["x_norm_clstoken"]
            else:
                raise RuntimeError("DINO returned no normalized patch or class tokens.")
        elif torch.is_tensor(output):
            features = output
        elif isinstance(output, (tuple, list)) and output:
            features = output[0]
        else:
            raise TypeError(f"DINO returned unsupported output type {type(output).__name__}.")
        return validate_token_features(features, source="DINO")

    def close(self) -> None:
        self.model = None
        self.hidden_size = None


class QwenVisionProvider:
    """Adapter for the existing Qwen-VL visual feature path."""

    def __init__(
        self,
        spec: VisionProviderSpec,
        *,
        device: torch.device | str,
        dtype: torch.dtype,
        image_size: int,
        loader: Callable[..., Any] | None = None,
    ) -> None:
        self.spec = spec
        self.device = torch.device(device)
        self.dtype = torch.float32 if self.device.type == "cpu" else dtype
        self.image_size = int(image_size)
        self.hidden_size: int | None = None
        self.model: torch.nn.Module | None = None
        self.processor: Any = None
        self._loader = loader

    def load(self) -> "QwenVisionProvider":
        if self.model is not None:
            return self
        if self._loader is not None:
            model, processor = self._loader(self.spec)
        else:
            from transformers import AutoProcessor, Qwen2_5_VLModel, Qwen2VLModel, Qwen3VLModel

            normalized = self.spec.model.lower()
            if "qwen3" in normalized:
                model_class = Qwen3VLModel
            elif "qwen2.5" in normalized or "qwen2_5" in normalized:
                model_class = Qwen2_5_VLModel
            elif "qwen2" in normalized:
                model_class = Qwen2VLModel
            else:
                raise ValueError(f"Unsupported Qwen-VL model {self.spec.model!r}.")
            processor = AutoProcessor.from_pretrained(self.spec.model)
            model = model_class.from_pretrained(self.spec.model, torch_dtype=self.dtype)

        self.processor = processor
        self.model = model.eval().requires_grad_(False).to(device=self.device, dtype=self.dtype)
        with torch.inference_mode():
            sample = self.preprocess(torch.zeros(1, 3, self.image_size, self.image_size))
            self.hidden_size = int(self.forward_features(sample).shape[-1])
        return self

    def preprocess(self, images: torch.Tensor) -> torch.Tensor:
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError(f"Qwen-VL expected RGB images shaped [B,3,H,W], got {tuple(images.shape)}.")
        return images.detach().float().clamp(0, 1).cpu()

    def forward_features(self, images: torch.Tensor) -> torch.Tensor:
        if self.model is None or self.processor is None:
            raise RuntimeError("Qwen-VL provider must be loaded before extracting features.")
        image_token = getattr(self.processor, "image_token", "<|image_pad|>")
        vision_start = getattr(self.processor, "vision_start_token", "")
        vision_end = getattr(self.processor, "vision_end_token", "")
        prompt = f"{vision_start}{image_token}{vision_end}"
        image_list = list(images.detach().float().clamp(0, 1).cpu())
        batch = self.processor(
            images=image_list,
            text=[prompt] * len(image_list),
            return_tensors="pt",
        )
        pixel_values = batch["pixel_values"].to(device=self.device, dtype=self.dtype)
        image_grid_thw = batch["image_grid_thw"].to(self.device)
        with torch.inference_mode():
            output = self.model.get_image_features(
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
                return_dict=True,
            )
        pooler_output = output.pooler_output
        if torch.is_tensor(pooler_output):
            features = pooler_output
        else:
            outputs = list(pooler_output)
            if not outputs:
                raise ValueError("Qwen-VL returned no visual features.")
            first_shape = outputs[0].shape
            if any(item.shape != first_shape for item in outputs):
                shapes = ", ".join(str(tuple(item.shape)) for item in outputs)
                raise ValueError(f"Qwen-VL returned variable token counts: {shapes}.")
            features = torch.stack(outputs)
        return validate_token_features(features, source="Qwen-VL")

    def close(self) -> None:
        self.model = None
        self.processor = None
        self.hidden_size = None


class CRadioVisionProvider:
    """C-RADIOv4-H spatial features loaded from a pinned Hugging Face revision."""

    def __init__(
        self,
        spec: VisionProviderSpec,
        *,
        device: torch.device | str,
        dtype: torch.dtype,
        image_size: int,
        loader: Callable[..., Any] | None = None,
    ) -> None:
        if spec.provider != "radio" or spec.model != "c-radio_v4-h":
            raise ValueError(f"CRadioVisionProvider cannot load {spec}.")
        self.spec = spec
        self.device = torch.device(device)
        self.dtype = dtype
        self.image_size = int(image_size)
        self.hidden_size: int | None = None
        self.model: torch.nn.Module | None = None
        self._loader = loader

    @property
    def revision(self) -> str:
        return self.spec.revision or DEFAULT_CRADIO_H_REVISION

    def load(self) -> "CRadioVisionProvider":
        if self.model is not None:
            return self

        try:
            model = self._load_model()
            if self.spec.adaptor != "backbone":
                self._attach_adaptor(model)
            model.eval().requires_grad_(False).to(device=self.device, dtype=self.dtype)
            self.model = model

            supported_size = model.get_nearest_supported_resolution(self.image_size, self.image_size)
            self.image_size, width = _resolution_pair(supported_size)
            if width != self.image_size:
                raise ValueError(
                    "C-RADIO returned a non-square preferred resolution for a square CREPA request: "
                    f"{self.image_size}x{width}."
                )

            with torch.inference_mode():
                sample = torch.zeros(
                    1,
                    3,
                    self.image_size,
                    self.image_size,
                    device=self.device,
                    dtype=self.dtype,
                )
                self.hidden_size = int(self.forward_features(sample).shape[-1])
        except torch.OutOfMemoryError as exc:
            self.close()
            raise RuntimeError(
                "C-RADIOv4-H ran out of memory while loading or probing its visual adaptor."
            ) from exc
        except ImportError as exc:
            self.close()
            raise RuntimeError(
                "C-RADIOv4-H is incompatible with the installed Transformers/timm interface."
            ) from exc
        except OSError as exc:
            self.close()
            raise RuntimeError(
                "C-RADIOv4-H could not be read from Hugging Face; verify network access and repository permissions."
            ) from exc
        except Exception:
            self.close()
            raise

        return self

    def _load_model(self) -> torch.nn.Module:
        if self._loader is not None:
            return self._loader(
                self.spec,
                repository=CRADIO_H_REPOSITORY,
                revision=self.revision,
                dtype=self.dtype,
            )

        from transformers import AutoModel

        return AutoModel.from_pretrained(
            CRADIO_H_REPOSITORY,
            revision=self.revision,
            trust_remote_code=True,
            dtype=self.dtype,
            low_cpu_mem_usage=True,
        )

    def _attach_adaptor(self, model: torch.nn.Module) -> None:
        """Restore only the selected visual adaptor omitted by the HF safetensors conversion."""

        from huggingface_hub import hf_hub_download
        from timm.models import clean_state_dict

        checkpoint_path = hf_hub_download(
            repo_id=CRADIO_H_REPOSITORY,
            filename=_CRADIO_RAW_CHECKPOINT,
            revision=self.revision,
        )
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        try:
            args = checkpoint["args"]
            raw_state = checkpoint.get("state_dict_ema") or checkpoint.get("state_dict")
            if raw_state is None:
                raise RuntimeError("C-RADIO checkpoint contains no model state dictionary.")
            state_dict = clean_state_dict(raw_state)

            adaptor_name = self.spec.adaptor
            teachers = list(getattr(args, "teachers", ()))
            teacher_index = next(
                (index for index, teacher in enumerate(teachers) if teacher.get("name") == adaptor_name),
                None,
            )
            if teacher_index is None:
                available = ", ".join(str(teacher.get("name")) for teacher in teachers)
                raise RuntimeError(
                    f"C-RADIO adaptor {adaptor_name!r} is not in the pinned checkpoint. Available: {available}."
                )
            teacher = teachers[teacher_index]
            adaptor_state = self._extract_adaptor_state(state_dict, teacher_index, adaptor_name)
            if not adaptor_state:
                raise RuntimeError(
                    f"C-RADIO checkpoint contains no weights for adaptor {adaptor_name!r}."
                )

            package = model.__class__.__module__.rsplit(".", 1)[0]
            generic_adaptor = importlib.import_module(f"{package}.adaptor_generic").GenericAdaptor
            adaptor = generic_adaptor(args, teacher, adaptor_state)
            cls_token_per_teacher = bool(getattr(args, "cls_token_per_teacher", True))
            adaptor.head_idx = teacher.get("token_slot", teacher_index) if cls_token_per_teacher else 0
            model.adaptors[adaptor_name] = adaptor
        finally:
            del checkpoint

    @staticmethod
    def _extract_adaptor_state(
        state_dict: dict[str, torch.Tensor],
        teacher_index: int,
        adaptor_name: str,
    ) -> dict[str, torch.Tensor]:
        prefixes = (
            (f"_heads.{teacher_index}", "summary"),
            (f"_heads.{adaptor_name}", "summary"),
            (f"_feature_projections.{teacher_index}", "feature"),
            (f"_feature_projections.{adaptor_name}", "feature"),
        )
        extracted: dict[str, torch.Tensor] = {}
        for key, value in state_dict.items():
            for prefix, target in prefixes:
                if key.startswith(prefix):
                    extracted[f"{target}{key[len(prefix):]}"] = value
                    break
        return extracted

    def preprocess(self, images: torch.Tensor) -> torch.Tensor:
        if self.model is None:
            raise RuntimeError("C-RADIO provider must be loaded before preprocessing images.")
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError(f"C-RADIO expected RGB images shaped [B,3,H,W], got {tuple(images.shape)}.")

        supported_size = self.model.get_nearest_supported_resolution(self.image_size, self.image_size)
        target_size = _resolution_pair(supported_size)
        images = images.detach().clamp(0, 1)
        if tuple(images.shape[-2:]) != target_size:
            images = F.interpolate(images.float(), size=target_size, mode="bilinear", align_corners=False)
        return images.to(device=self.device, dtype=self.dtype)

    def forward_features(self, images: torch.Tensor) -> torch.Tensor:
        if self.model is None:
            raise RuntimeError("C-RADIO provider must be loaded before extracting features.")
        with torch.inference_mode():
            output = self.model(images.to(device=self.device, dtype=self.dtype))

        adaptor_name = self.spec.adaptor or "backbone"
        if isinstance(output, dict):
            if adaptor_name not in output:
                available = ", ".join(sorted(str(key) for key in output))
                raise RuntimeError(
                    f"C-RADIO did not return requested adaptor {adaptor_name!r}. Available: {available}."
                )
            selected = output[adaptor_name]
        elif adaptor_name == "backbone" and isinstance(output, (tuple, list)) and len(output) == 2:
            selected = output
        else:
            raise TypeError(
                f"C-RADIO returned {type(output).__name__}; expected an explicit {adaptor_name!r} output mapping."
            )

        features = getattr(selected, "features", None)
        if features is None and adaptor_name == "backbone" and isinstance(selected, (tuple, list)):
            features = selected[1]
        if features is None:
            raise TypeError(f"C-RADIO adaptor {adaptor_name!r} returned no explicit spatial features.")
        return validate_token_features(features, source=f"C-RADIO adaptor {adaptor_name!r}")

    def close(self) -> None:
        self.model = None
        self.hidden_size = None


def create_default_vision_provider_registry() -> VisionProviderRegistry:
    registry = VisionProviderRegistry()
    registry.register("dino", DinoVisionProvider)
    registry.register("qwen-vl", QwenVisionProvider)
    registry.register("radio", CRadioVisionProvider)
    return registry


def _resolution_pair(value: Any) -> tuple[int, int]:
    if hasattr(value, "height") and hasattr(value, "width"):
        return int(value.height), int(value.width)
    if isinstance(value, (tuple, list)) and len(value) == 2:
        return int(value[0]), int(value[1])
    raise TypeError(f"Unsupported C-RADIO resolution value: {value!r}.")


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

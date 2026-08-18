"""Typed output and loss contracts for official Sapiens2 1B dense teachers."""

from __future__ import annotations

import gc
import hashlib
import json
import logging
import os
import time
from contextlib import nullcontext
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)


def _trim_process_heap() -> None:
    """Return freed CPU activation pages to Linux after a large offloaded backward graph."""
    if os.name != "posix":
        return
    try:
        import ctypes

        malloc_trim = getattr(ctypes.CDLL(None), "malloc_trim", None)
        if malloc_trim is not None:
            malloc_trim(0)
    except (AttributeError, OSError):
        logger.debug("Linux heap trimming is unavailable.", exc_info=True)

from simpletuner.helpers.training.auxiliary_cache import (
    AuxiliaryCacheKey,
    AtomicTensorCache,
    CacheCorruptionError,
    ProgressHeartbeat,
)
from simpletuner.helpers.training.auxiliary_schedule import (
    SAPIENS2_DENSE_INTERVAL,
    SAPIENS2_DENSE_PRIORITY,
    SAPIENS2_IDENTITY_PRIORITY,
    AuxiliarySchedule,
    PeriodicAuxiliary,
)
from simpletuner.helpers.training.identity_anchor import decode_clean_latents, estimate_clean_latents
from simpletuner.helpers.training.sapiens2 import (
    SAPIENS2_DENSE_1B_ASSETS,
    Sapiens2DenseAssetSpec,
    place_sapiens2_model,
    scaled_sapiens2_size,
    sapiens2_model_load_kwargs,
)


class DenseTask(str, Enum):
    POSE = "pose"
    SEG = "seg"
    NORMAL = "normal"
    POINTMAP = "pointmap"
    MATTING = "matting"


DENSE_TASK_ORDER = tuple(DenseTask)


@dataclass(frozen=True, slots=True)
class DenseTaskContract:
    output_field: str
    channels: int
    units: str
    interpolation: str = "bilinear"


_TASK_CONTRACTS = {
    DenseTask.POSE: DenseTaskContract("heatmaps", 308, "confidence_heatmap"),
    DenseTask.SEG: DenseTaskContract("logits", 29, "class_logits"),
    DenseTask.NORMAL: DenseTaskContract("normals", 3, "unit_camera_vector"),
    DenseTask.POINTMAP: DenseTaskContract("pointmaps", 3, "metric_camera_xyz"),
    DenseTask.MATTING: DenseTaskContract("alphas", 1, "alpha"),
}


class DenseTaskAdapter:
    """Normalize one Transformers task output and compare it to a cached target."""

    def __init__(self, task: DenseTask | str, *, asset: Sapiens2DenseAssetSpec | None = None) -> None:
        self.task = DenseTask(task)
        self.contract = _TASK_CONTRACTS[self.task]
        self.asset = asset or SAPIENS2_DENSE_1B_ASSETS[self.task.value]
        if self.asset.task != self.task.value:
            raise ValueError(
                f"Sapiens2 dense asset task {self.asset.task} does not match adapter task {self.task.value}."
            )

    def extract(self, output: Any) -> torch.Tensor:
        value = output.get(self.contract.output_field) if isinstance(output, Mapping) else getattr(
            output, self.contract.output_field, None
        )
        if not torch.is_tensor(value):
            raise TypeError(
                f"Sapiens2 {self.task.value} output must provide tensor field {self.contract.output_field!r}."
            )
        self._validate_map(value, name="prediction")

        if self.task is DenseTask.POINTMAP:
            scales = output.get("scales") if isinstance(output, Mapping) else getattr(output, "scales", None)
            if scales is not None:
                if not torch.is_tensor(scales) or scales.shape[0] != value.shape[0]:
                    raise ValueError("Sapiens2 pointmap scales must be a tensor with one value per batch item.")
                while scales.ndim < value.ndim:
                    scales = scales.unsqueeze(-1)
                if not torch.isfinite(scales).all() or bool((scales <= 0).any()):
                    raise ValueError("Sapiens2 pointmap scales must be finite and positive.")
                value = value / scales.to(device=value.device, dtype=value.dtype)
        elif self.task is DenseTask.NORMAL:
            value = F.normalize(value, p=2, dim=1, eps=1e-8)
        elif self.task is DenseTask.MATTING:
            value = value.clamp(0.0, 1.0)

        if not torch.isfinite(value).all():
            raise ValueError(f"Sapiens2 {self.task.value} prediction contains non-finite values.")
        return value

    def valid_mask(self, target: torch.Tensor, *, mask: torch.Tensor | None = None) -> torch.Tensor:
        if not torch.is_tensor(target):
            raise TypeError("Sapiens2 dense target must be a tensor.")
        if self.task is DenseTask.SEG:
            if target.ndim == 4 and target.shape[1] == 1:
                target = target[:, 0]
            if target.ndim != 3:
                raise ValueError("Sapiens2 segmentation targets must have shape BHW or B1HW.")
            valid = torch.isfinite(target) & (target >= 0) & (target < self.contract.channels)
            valid = valid.unsqueeze(1)
        else:
            self._validate_map(target, name="target")
            valid = torch.isfinite(target).all(dim=1, keepdim=True)
            if self.task in {DenseTask.NORMAL, DenseTask.POINTMAP}:
                valid &= torch.linalg.vector_norm(target.float(), dim=1, keepdim=True) > 1e-8
            elif self.task is DenseTask.MATTING:
                valid &= ((target >= 0.0) & (target <= 1.0)).all(dim=1, keepdim=True)

        if mask is not None:
            external = self._prepare_external_mask(mask, target_size=valid.shape[-2:], batch_size=valid.shape[0])
            valid &= external
        return valid.to(dtype=torch.float32)

    def loss(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
        *,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        self._validate_map(prediction, name="prediction")
        target_size = tuple(target.shape[-2:])
        prediction = self.resize_prediction(prediction, target_size)
        valid = self.valid_mask(target, mask=mask).to(device=prediction.device)

        if self.task is DenseTask.SEG:
            labels = target[:, 0] if target.ndim == 4 else target
            labels = labels.to(device=prediction.device, dtype=torch.long)
            safe_labels = torch.where(valid[:, 0].bool(), labels, torch.zeros_like(labels))
            values = F.cross_entropy(prediction.float(), safe_labels, reduction="none").unsqueeze(1)
            return _masked_mean(values, valid)

        target = target.to(device=prediction.device, dtype=prediction.dtype)
        if self.task is DenseTask.POSE:
            values = (prediction.float() - target.float()).pow(2)
        elif self.task is DenseTask.NORMAL:
            prediction = F.normalize(prediction.float(), p=2, dim=1, eps=1e-8)
            target = F.normalize(target.float(), p=2, dim=1, eps=1e-8)
            values = 1.0 - (prediction * target).sum(dim=1, keepdim=True)
        else:
            values = torch.sqrt((prediction.float() - target.float()).pow(2) + 1e-6)
        return _masked_mean(values, valid)

    def target_from_output(self, output: Any, *, output_size: tuple[int, int]) -> torch.Tensor:
        prediction = self.resize_prediction(self.extract(output), output_size)
        if self.task is DenseTask.SEG:
            return prediction.argmax(dim=1).to(dtype=torch.long)
        return prediction

    def resize_prediction(self, prediction: torch.Tensor, target_size: tuple[int, int]) -> torch.Tensor:
        if tuple(prediction.shape[-2:]) != target_size:
            prediction = F.interpolate(
                prediction,
                size=target_size,
                mode=self.contract.interpolation,
                align_corners=False,
            )
        if self.task is DenseTask.NORMAL:
            prediction = F.normalize(prediction, p=2, dim=1, eps=1e-8)
        return prediction

    def _validate_map(self, value: torch.Tensor, *, name: str) -> None:
        if value.ndim != 4:
            raise ValueError(f"Sapiens2 {self.task.value} {name} must be a BCHW tensor.")
        if value.shape[1] != self.contract.channels:
            raise ValueError(
                f"Sapiens2 {self.task.value} {name} must have {self.contract.channels} channels; "
                f"received {value.shape[1]}."
            )

    @staticmethod
    def _prepare_external_mask(
        mask: torch.Tensor,
        *,
        target_size: tuple[int, int],
        batch_size: int,
    ) -> torch.Tensor:
        if not torch.is_tensor(mask):
            raise TypeError("Sapiens2 dense valid mask must be a tensor.")
        if mask.ndim == 3:
            mask = mask.unsqueeze(1)
        if mask.ndim != 4 or mask.shape[0] != batch_size:
            raise ValueError("Sapiens2 dense valid mask must have shape BHW or BCHW.")
        mask = torch.isfinite(mask) & (mask > 0)
        if mask.shape[1] != 1:
            mask = mask.any(dim=1, keepdim=True)
        if tuple(mask.shape[-2:]) != target_size:
            mask = F.interpolate(mask.float(), size=target_size, mode="nearest").bool()
        return mask


def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask = mask.to(device=values.device, dtype=values.dtype)
    if mask.shape[1] == 1 and values.shape[1] != 1:
        mask = mask.expand(-1, values.shape[1], -1, -1)
    denominator = mask.sum()
    if not bool(denominator > 0):
        raise ValueError("Sapiens2 dense target contains no valid pixels.")
    return (values * mask).sum() / denominator


DENSE_TASK_ADAPTERS = {task: DenseTaskAdapter(task) for task in DENSE_TASK_ORDER}


DENSE_TARGET_CACHE_SCHEMA_VERSION = 1
DENSE_PREPROCESS_VERSION = "transformers-sapiens2-5.15-v1"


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


def _config_tasks(value: Any) -> tuple[DenseTask, ...]:
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.startswith("["):
            try:
                value = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError("sapiens2_dense_anchor_tasks must be a list or comma-separated task names") from exc
        else:
            value = [item.strip() for item in stripped.split(",") if item.strip()]
    if not isinstance(value, (list, tuple)):
        raise ValueError("sapiens2_dense_anchor_tasks must be a list or comma-separated task names")
    try:
        tasks = tuple(DenseTask(item) for item in value)
    except ValueError as exc:
        raise ValueError("Sapiens2 dense tasks must use pose, seg, normal, pointmap, or matting") from exc
    if not tasks or len(tasks) != len(set(tasks)):
        raise ValueError("Sapiens2 dense tasks must be a non-empty unique sequence")
    return tasks


@dataclass(frozen=True, slots=True)
class DenseAnchorConfig:
    """Validated production configuration for rotating Sapiens2 1B dense anchors."""

    enabled: bool = False
    model_size: str = "1b"
    tasks: tuple[DenseTask, ...] = DENSE_TASK_ORDER
    weight: float = 0.02
    task_weights: Mapping[DenseTask, float] | None = None
    start_step: int = 0
    end_step: int = 0
    every_n_steps: int = SAPIENS2_DENSE_INTERVAL
    target_cache_dir: str | None = None
    strict_targets: bool = True
    predict_x0: bool = True
    decode_mode: str = "tae"
    keep_loaded: bool = False
    local_files_only: bool = False
    asset_specs: Mapping[DenseTask, Sapiens2DenseAssetSpec] | None = None
    precision: str = "auto"
    teacher_cache: str = "none"
    prefetch_teachers: bool = False
    saved_tensor_gpu_budget_mb: int = 0
    compile_teacher: bool = False
    teacher_input_scale: float = 1.0

    @classmethod
    def from_config(cls, config: Any) -> "DenseAnchorConfig":
        enabled = _config_bool(config, "sapiens2_dense_anchor_enabled", False)
        model_size = str(_config_value(config, "sapiens2_model_size", "1b")).strip().lower()
        if model_size != "1b":
            raise ValueError("Sapiens2 dense anchoring supports only the maintained 1B models")
        tasks = _config_tasks(_config_value(config, "sapiens2_dense_anchor_tasks", [task.value for task in DENSE_TASK_ORDER]))
        weight = float(_config_value(config, "sapiens2_dense_anchor_weight", 0.02))
        task_defaults = {
            DenseTask.POSE: 0.5,
            DenseTask.SEG: 1.0,
            DenseTask.NORMAL: 1.0,
            DenseTask.POINTMAP: 0.25,
            DenseTask.MATTING: 0.25,
        }
        task_weights = {
            task: float(_config_value(config, f"sapiens2_dense_{task.value}_weight", task_defaults[task]))
            for task in tasks
        }
        start_step = int(_config_value(config, "sapiens2_dense_start_step", 0))
        end_step = int(_config_value(config, "sapiens2_dense_end_step", 0))
        every_n_steps = int(_config_value(config, "sapiens2_dense_every_n_steps", SAPIENS2_DENSE_INTERVAL))
        strict_targets = _config_bool(config, "sapiens2_dense_strict_targets", True)
        predict_x0 = _config_bool(config, "sapiens2_dense_predict_x0", True)
        decode_mode = str(_config_value(config, "sapiens2_dense_decode_mode", "tae")).strip().lower()
        precision = str(_config_value(config, "sapiens2_precision", "auto")).strip().lower()
        teacher_cache = str(_config_value(config, "sapiens2_dense_teacher_cache", "none")).strip().lower()
        prefetch_teachers = _config_bool(config, "sapiens2_dense_prefetch_teachers", False)
        saved_tensor_gpu_budget_mb = int(
            _config_value(config, "sapiens2_dense_saved_tensor_gpu_budget_mb", 0)
        )
        compile_teacher = _config_bool(config, "sapiens2_dense_compile", False)
        teacher_input_scale = float(_config_value(config, "sapiens2_dense_teacher_input_scale", 1.0))
        if weight < 0 or any(value < 0 for value in task_weights.values()):
            raise ValueError("Sapiens2 dense weights must be non-negative")
        if start_step < 0 or end_step < 0 or (end_step and end_step < start_step):
            raise ValueError("Sapiens2 dense start/end steps are invalid")
        if every_n_steps <= 0:
            raise ValueError("Sapiens2 dense cadence must be positive")
        if decode_mode not in {"tae", "vae"}:
            raise ValueError("Sapiens2 dense decode mode must be 'tae' or 'vae'")
        if precision not in {"auto", "bf16", "nf4-bnb", "fp8-torchao"}:
            raise ValueError("Sapiens2 precision must be 'auto', 'bf16', 'nf4-bnb', or 'fp8-torchao'")
        if teacher_cache not in {"none", "cpu"}:
            raise ValueError("Sapiens2 dense teacher cache must be 'none' or 'cpu'")
        if saved_tensor_gpu_budget_mb < 0:
            raise ValueError("Sapiens2 dense saved-tensor GPU budget must be non-negative")
        if not 0.25 <= teacher_input_scale <= 1.0:
            raise ValueError("Sapiens2 dense teacher input scale must be between 0.25 and 1.0")
        if enabled and not strict_targets:
            raise ValueError("enabled Sapiens2 dense anchoring requires strict complete targets")
        if enabled and not predict_x0:
            raise ValueError("enabled Sapiens2 dense anchoring requires decoded predicted-x0 supervision")
        assets = {}
        for task in tasks:
            canonical = SAPIENS2_DENSE_1B_ASSETS[task.value]
            assets[task] = Sapiens2DenseAssetSpec(
                task=task.value,
                repo_id=str(_config_value(config, f"sapiens2_dense_{task.value}_repo", canonical.repo_id)).strip(),
                revision=str(_config_value(config, f"sapiens2_dense_{task.value}_revision", canonical.revision)).strip(),
            )
        cache_dir = _config_value(config, "sapiens2_dense_target_cache_dir", None) or None
        return cls(
            enabled=enabled,
            model_size=model_size,
            tasks=tasks,
            weight=weight,
            task_weights=task_weights,
            start_step=start_step,
            end_step=end_step,
            every_n_steps=every_n_steps,
            target_cache_dir=str(cache_dir) if cache_dir is not None else None,
            strict_targets=strict_targets,
            predict_x0=predict_x0,
            decode_mode=decode_mode,
            keep_loaded=_config_bool(config, "sapiens2_dense_keep_loaded", False),
            local_files_only=_config_bool(config, "local_files_only", False),
            asset_specs=assets,
            precision=precision,
            teacher_cache=teacher_cache,
            prefetch_teachers=prefetch_teachers,
            saved_tensor_gpu_budget_mb=saved_tensor_gpu_budget_mb,
            compile_teacher=compile_teacher,
            teacher_input_scale=teacher_input_scale,
        )

    def resolved_cache_dir(self) -> Path:
        if self.target_cache_dir:
            return Path(self.target_cache_dir).expanduser()
        return Path("~/.cache/simpletuner/sapiens2_dense").expanduser()


def dense_sample_id(data_backend_id: str, source_identifier: str) -> str:
    """Return a stable lookup ID without exposing the backend name or source path."""

    backend = str(data_backend_id).strip()
    source = str(source_identifier).strip()
    if not backend or not source:
        raise ValueError("dense sample IDs require a data backend and source identifier")
    return hashlib.sha256(f"{backend}\0{source}".encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class Sapiens2DensePreprocessSpec:
    task: DenseTask
    size: tuple[int, int] = (1024, 768)
    mean: tuple[float, float, float] = (0.485, 0.456, 0.406)
    std: tuple[float, float, float] = (0.229, 0.224, 0.225)
    interpolation: str = "bilinear"
    version: str = DENSE_PREPROCESS_VERSION

    @property
    def do_pad(self) -> bool:
        return self.task in {DenseTask.NORMAL, DenseTask.POINTMAP}

    def cache_identity(self) -> dict:
        return {
            "version": self.version,
            "size": list(self.size),
            "mean": list(self.mean),
            "std": list(self.std),
            "interpolation": self.interpolation,
            "do_pad": self.do_pad,
        }

    @classmethod
    def from_processor(cls, task: DenseTask | str, processor) -> "Sapiens2DensePreprocessSpec":
        spec = cls(DenseTask(task))
        size = getattr(processor, "size", None)
        if isinstance(size, Mapping):
            resolved_size = (size.get("height"), size.get("width"))
        elif size is not None:
            resolved_size = (getattr(size, "height", None), getattr(size, "width", None))
        else:
            resolved_size = None
        matches = (
            resolved_size == spec.size
            and tuple(getattr(processor, "image_mean", ())) == spec.mean
            and tuple(getattr(processor, "image_std", ())) == spec.std
            and getattr(processor, "do_resize", None) is True
            and getattr(processor, "do_rescale", None) is True
            and getattr(processor, "do_normalize", None) is True
            and bool(getattr(processor, "do_pad", False)) is spec.do_pad
            and getattr(processor, "resample", None) == 2
        )
        if not matches:
            raise ValueError(f"Sapiens2 {spec.task.value} preprocessing metadata does not match its pinned contract.")
        return spec


class Sapiens2DenseTeacher:
    """One frozen dense task model with differentiable-equivalent tensor preprocessing."""

    def __init__(self, model, asset: Sapiens2DenseAssetSpec, preprocess_spec: Sapiens2DensePreprocessSpec) -> None:
        self.model = model
        self.asset = asset
        self.preprocess_spec = preprocess_spec
        self.adapter = DENSE_TASK_ADAPTERS[DenseTask(asset.task)]
        enable_checkpointing = getattr(self.model, "gradient_checkpointing_enable", None)
        if callable(enable_checkpointing) and not getattr(self.model, "is_loaded_in_4bit", False):
            enable_checkpointing(gradient_checkpointing_kwargs={"use_reentrant": False})

    @property
    def device(self) -> torch.device:
        try:
            return next(self.model.parameters()).device
        except StopIteration:
            return torch.device("cpu")

    @property
    def dtype(self) -> torch.dtype:
        try:
            return next(self.model.parameters()).dtype
        except StopIteration:
            return torch.bfloat16

    def to(self, device: torch.device | str) -> "Sapiens2DenseTeacher":
        place_sapiens2_model(self.model, device)
        return self

    def offload(self) -> None:
        self.model.to(device="cpu")

    def preprocess(self, images: torch.Tensor, *, input_scale: float = 1.0) -> torch.Tensor:
        if not torch.is_tensor(images) or images.ndim != 4 or images.shape[1] != 3:
            raise ValueError("Sapiens2 dense inputs must be BCHW tensors with three RGB channels.")
        if images.is_floating_point():
            prepared = images.to(device=self.device, dtype=self.dtype)
        else:
            prepared = images.to(device=self.device, dtype=self.dtype) / 255.0
        if not torch.isfinite(prepared).all():
            raise ValueError("Sapiens2 dense input contains non-finite pixels.")
        target_size = scaled_sapiens2_size(self.preprocess_spec.size, input_scale)
        if self.preprocess_spec.do_pad:
            prepared = _resize_and_pad(prepared, target_size)
        elif tuple(prepared.shape[-2:]) != target_size:
            prepared = F.interpolate(
                prepared,
                size=target_size,
                mode=self.preprocess_spec.interpolation,
                align_corners=False,
            )
        mean = torch.tensor(self.preprocess_spec.mean, device=prepared.device, dtype=prepared.dtype).view(1, 3, 1, 1)
        std = torch.tensor(self.preprocess_spec.std, device=prepared.device, dtype=prepared.dtype).view(1, 3, 1, 1)
        return (prepared - mean) / std

    def target(self, image: torch.Tensor, *, output_size: tuple[int, int]) -> torch.Tensor:
        with torch.no_grad():
            output = self.model(pixel_values=self.preprocess(image))
            target = self.adapter.target_from_output(output, output_size=output_size)
        return target.detach().to(device="cpu").requires_grad_(False)

    def prediction(
        self,
        images: torch.Tensor,
        *,
        output_size: tuple[int, int],
        input_scale: float = 1.0,
    ) -> torch.Tensor:
        prepared = self.preprocess(images, input_scale=input_scale)
        if self.adapter.task is DenseTask.POINTMAP and input_scale < 1.0:
            output = self._scaled_pointmap_output(prepared)
        else:
            output = self.model(pixel_values=prepared)
        return self.adapter.resize_prediction(self.adapter.extract(output), output_size)

    def _scaled_pointmap_output(self, pixel_values: torch.Tensor) -> Mapping[str, torch.Tensor | None]:
        """Run a flexible pointmap grid while preserving the fixed-grid metric scale head."""
        outputs = self.model.model(pixel_values)
        patch_size = self.model.config.patch_size
        if isinstance(patch_size, int):
            patch_height = patch_width = patch_size
        else:
            patch_height, patch_width = patch_size
        batch_size, _, height, width = pixel_values.shape
        grid_height, grid_width = height // patch_height, width // patch_width
        patch_tokens = outputs.last_hidden_state[:, 1 + self.model.config.num_register_tokens :]
        feature_map = patch_tokens.transpose(1, 2).reshape(batch_size, -1, grid_height, grid_width)
        pointmaps = self.model.decode_head(feature_map)

        scale_head = self.model.scale_head
        if isinstance(scale_head, torch.nn.Identity):
            scales = None
        else:
            official_height, official_width = self.preprocess_spec.size
            official_grid = (official_height // patch_height, official_width // patch_width)
            scale_features = F.interpolate(feature_map, size=official_grid, mode="bilinear", align_corners=False)
            scales = scale_head(scale_features)
        return {"pointmaps": pointmaps, "scales": scales}


class Sapiens2DenseTeacherManager:
    """Load exactly one official Sapiens2 1B dense teacher at a time."""

    def __init__(
        self,
        *,
        cache_dir: Path | str,
        model_loader: Callable | None = None,
        processor_loader: Callable | None = None,
        cache_clearer: Callable[[], None] | None = None,
        heap_trimmer: Callable[[], None] | None = None,
        precision: str = "auto",
        cache_teachers: bool = False,
        compile_teacher: bool = False,
    ) -> None:
        self.cache_dir = Path(cache_dir).expanduser()
        self.model_loader = model_loader or self._load_model
        self.processor_loader = processor_loader or self._load_processor
        self.cache_clearer = cache_clearer or self._clear_accelerator_cache
        self.heap_trimmer = heap_trimmer or _trim_process_heap
        self.precision = precision
        self.cache_teachers = bool(cache_teachers)
        self.compile_teacher = bool(compile_teacher)
        self.teacher: Sapiens2DenseTeacher | None = None
        self._teacher_cache: dict[tuple[str, str, str], Sapiens2DenseTeacher] = {}

    @staticmethod
    def _cache_key(spec: Sapiens2DenseAssetSpec) -> tuple[str, str, str]:
        return spec.task, spec.repo_id, spec.revision

    @staticmethod
    def _load_model(repo_id: str, **kwargs):
        from transformers import (
            Sapiens2ForImageMatting,
            Sapiens2ForNormalEstimation,
            Sapiens2ForPointmapEstimation,
            Sapiens2ForPoseEstimation,
            Sapiens2ForSemanticSegmentation,
        )

        task = DenseTask(kwargs.pop("task"))
        model_classes = {
            DenseTask.POSE: Sapiens2ForPoseEstimation,
            DenseTask.SEG: Sapiens2ForSemanticSegmentation,
            DenseTask.NORMAL: Sapiens2ForNormalEstimation,
            DenseTask.POINTMAP: Sapiens2ForPointmapEstimation,
            DenseTask.MATTING: Sapiens2ForImageMatting,
        }
        return model_classes[task].from_pretrained(repo_id, **kwargs)

    @staticmethod
    def _load_processor(repo_id: str, **kwargs):
        from transformers import AutoImageProcessor

        return AutoImageProcessor.from_pretrained(repo_id, **kwargs)

    @staticmethod
    def _clear_accelerator_cache() -> None:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def load(
        self,
        *,
        spec: Sapiens2DenseAssetSpec,
        device: torch.device | str,
        local_files_only: bool = False,
    ) -> Sapiens2DenseTeacher:
        if self.teacher is not None:
            if self.teacher.asset != spec:
                if not self.cache_teachers:
                    raise RuntimeError("unload the resident Sapiens2 dense teacher before loading another task")
                self.unload()
            else:
                return self.teacher.to(device)
        cache_key = self._cache_key(spec)
        cached = self._teacher_cache.get(cache_key)
        if cached is not None:
            self.teacher = cached.to(device)
            return self.teacher.to(device)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        kwargs = {
            "revision": spec.revision,
            "cache_dir": str(self.cache_dir),
            "local_files_only": local_files_only,
        }
        model = None
        try:
            processor = self.processor_loader(spec.repo_id, **kwargs)
            preprocess_spec = Sapiens2DensePreprocessSpec.from_processor(spec.task, processor)
            model = self.model_loader(
                spec.repo_id,
                **kwargs,
                task=spec.task,
                **sapiens2_model_load_kwargs(self.precision, device),
            )
            model.eval().requires_grad_(False)
            place_sapiens2_model(model, device)
            if self.compile_teacher:
                model = torch.compile(model, fullgraph=False, dynamic=False, mode="reduce-overhead")
            self.teacher = Sapiens2DenseTeacher(model, spec, preprocess_spec)
            if self.cache_teachers:
                self._teacher_cache[cache_key] = self.teacher
        except BaseException:
            if model is not None:
                model.to(device="cpu")
                del model
            gc.collect()
            self.cache_clearer()
            raise
        return self.teacher

    def unload(self) -> None:
        teacher = self.teacher
        self.teacher = None
        if teacher is not None:
            teacher.offload()
            if not self.cache_teachers:
                del teacher
                gc.collect()
            self.cache_clearer()
            self.heap_trimmer()

    def clear(self) -> None:
        teachers = list(self._teacher_cache.values())
        if self.teacher is not None and all(self.teacher is not cached for cached in teachers):
            teachers.append(self.teacher)
        self.teacher = None
        self._teacher_cache.clear()
        for teacher in teachers:
            teacher.offload()
        teachers.clear()
        gc.collect()
        self.cache_clearer()
        self.heap_trimmer()

    def prefetch(
        self,
        specs: Sequence[Sapiens2DenseAssetSpec],
        *,
        device: torch.device | str,
        local_files_only: bool = False,
    ) -> None:
        if not self.cache_teachers:
            return
        for spec in specs:
            self.load(spec=spec, device=device, local_files_only=local_files_only)
            self.unload()


@dataclass(frozen=True, slots=True)
class DenseTargetRequest:
    sample_id: str
    source_fingerprint: str
    dataset_fingerprint: str
    transform: Mapping
    image: torch.Tensor | None
    output_size: tuple[int, int]
    target_parameters: Mapping
    image_loader: Callable[[], torch.Tensor] | None = None

    def __post_init__(self) -> None:
        for name in ("sample_id", "source_fingerprint", "dataset_fingerprint"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        if not isinstance(self.transform, Mapping) or not isinstance(self.target_parameters, Mapping):
            raise TypeError("dense target transform and target_parameters must be mappings")
        if self.image is None and not callable(self.image_loader):
            raise TypeError("dense target source requires an image tensor or lazy image loader")
        if self.image is not None:
            self._validate_image(self.image)
        if (
            len(self.output_size) != 2
            or any(isinstance(value, bool) or not isinstance(value, int) or value <= 0 for value in self.output_size)
        ):
            raise ValueError("dense target output_size must contain two positive integers")

    @staticmethod
    def _validate_image(image: torch.Tensor) -> None:
        if not torch.is_tensor(image):
            raise TypeError("dense target source image must be a tensor")
        if image.ndim != 4 or image.shape[0] != 1 or image.shape[1] != 3:
            raise ValueError("dense target source image must have shape 1x3xHxW")
        if not torch.isfinite(image).all():
            raise ValueError("dense target source image contains non-finite pixels")

    def load_image(self) -> torch.Tensor:
        image = self.image if self.image is not None else self.image_loader()
        self._validate_image(image)
        return image


class DenseTargetRequestBuilder:
    """Build privacy-safe lazy requests from the selected image-backend manifests."""

    def __init__(
        self,
        *,
        state_tracker=None,
        source_fingerprint: Callable[[Mapping, str, Mapping], str] | None = None,
        image_loader: Callable[[Mapping, str, Mapping], Callable[[], torch.Tensor]] | None = None,
        path_union: Callable[[str, tuple[str, ...]], tuple[str, ...]] | None = None,
    ) -> None:
        if state_tracker is None:
            from simpletuner.helpers.training.state_tracker import StateTracker

            state_tracker = StateTracker
        self.state_tracker = state_tracker
        self.source_fingerprint = source_fingerprint or self._source_fingerprint
        self.image_loader = image_loader or self._image_loader
        self.path_union = path_union or self._distributed_path_union

    @staticmethod
    def _distributed_path_union(backend_id: str, paths: tuple[str, ...]) -> tuple[str, ...]:
        del backend_id
        distributed = getattr(torch, "distributed", None)
        if (
            distributed is None
            or not distributed.is_available()
            or not distributed.is_initialized()
            or distributed.get_world_size() <= 1
        ):
            return paths
        gathered: list[tuple[str, ...] | None] = [None] * distributed.get_world_size()
        distributed.all_gather_object(gathered, paths)
        return tuple(sorted({path for rank_paths in gathered if rank_paths for path in rank_paths}))

    @staticmethod
    def _selected_paths(backend: Mapping, state_tracker) -> tuple[str, ...]:
        metadata_backend = backend.get("metadata_backend")
        buckets = getattr(metadata_backend, "aspect_ratio_bucket_indices", None)
        selected: list[str] = []
        if isinstance(buckets, Mapping):
            for paths in buckets.values():
                if isinstance(paths, (list, tuple, set)):
                    selected.extend(str(path) for path in paths)
        if not selected:
            discovered = state_tracker.get_image_files(data_backend_id=backend["id"])
            candidates = discovered.keys() if isinstance(discovered, Mapping) else (discovered or ())
            selected.extend(str(path) for path in candidates)
        return tuple(sorted(set(selected)))

    @staticmethod
    def _metadata(backend: Mapping, filepath: str) -> Mapping:
        metadata_backend = backend.get("metadata_backend")
        if metadata_backend is None:
            raise ValueError("Sapiens2 dense preflight requires a metadata backend")
        metadata = metadata_backend.get_metadata_by_filepath(filepath)
        if not isinstance(metadata, Mapping):
            raise ValueError("Sapiens2 dense preflight requires geometry metadata for every selected sample")
        required = ("original_size", "intermediary_size", "target_size", "crop_coordinates", "aspect_ratio")
        if any(name not in metadata for name in required):
            raise ValueError("Sapiens2 dense preflight sample metadata is missing transformed-image geometry")
        return metadata

    @staticmethod
    def _source_fingerprint(backend: Mapping, filepath: str, _metadata: Mapping) -> str:
        data_backend = backend.get("data_backend")
        if data_backend is None:
            raise ValueError("Sapiens2 dense preflight requires an image data backend")
        raw = data_backend.read(filepath)
        if hasattr(raw, "getvalue"):
            raw = raw.getvalue()
        if isinstance(raw, str):
            raw = raw.encode("utf-8")
        if isinstance(raw, (bytes, bytearray, memoryview)):
            payload = bytes(raw)
        elif torch.is_tensor(raw):
            payload = raw.detach().cpu().contiguous().numpy().tobytes()
        elif hasattr(raw, "tobytes"):
            payload = raw.tobytes()
        else:
            raise TypeError("image data backend returned an unsupported source payload for fingerprinting")
        return hashlib.sha256(payload).hexdigest()

    @staticmethod
    def _image_loader(backend: Mapping, filepath: str, metadata: Mapping) -> Callable[[], torch.Tensor]:
        data_backend = backend.get("data_backend")
        original_size = tuple(int(value) for value in metadata["original_size"])
        intermediary_size = tuple(int(value) for value in metadata["intermediary_size"])
        target_size = tuple(int(value) for value in metadata["target_size"])
        crop_top, crop_left = (int(value) for value in metadata["crop_coordinates"])

        def load() -> torch.Tensor:
            import numpy as np
            from PIL import Image
            from PIL.ImageOps import exif_transpose

            image = data_backend.read_image(filepath)
            if image is None:
                raise FileNotFoundError("selected dense-anchor source image could not be read")
            if not isinstance(image, Image.Image):
                image = Image.fromarray(np.asarray(image))
            image = exif_transpose(image).convert("RGB")
            if tuple(image.size) != original_size:
                raise ValueError("dense-anchor source dimensions differ from cached training metadata")
            if tuple(image.size) != intermediary_size:
                image = image.resize(intermediary_size, Image.Resampling.LANCZOS)
            target_width, target_height = target_size
            right = crop_left + target_width
            bottom = crop_top + target_height
            if crop_top < 0 or crop_left < 0 or right > image.width or bottom > image.height:
                raise ValueError("dense-anchor crop metadata exceeds the transformed source image")
            if tuple(image.size) != target_size or crop_top or crop_left:
                image = image.crop((crop_left, crop_top, right, bottom))
            pixels = np.asarray(image, dtype=np.float32) / 255.0
            return torch.from_numpy(pixels).permute(2, 0, 1).contiguous().unsqueeze(0)

        return load

    @staticmethod
    def _digest(value: Any) -> str:
        rendered = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
        return hashlib.sha256(rendered.encode("utf-8")).hexdigest()

    def build(self) -> tuple[DenseTargetRequest, ...]:
        requests = []
        backends = self.state_tracker.get_data_backends(_type="image", _types=("image",))
        for backend_id, raw_backend in sorted(backends.items()):
            if raw_backend.get("dataset_type", "image") != "image":
                continue
            backend = dict(raw_backend)
            backend.setdefault("id", backend_id)
            paths = self.path_union(backend_id, self._selected_paths(backend, self.state_tracker))
            dataset_fingerprint = self._digest(
                {
                    "backend_config": backend.get("config", {}),
                    "selected_samples": [hashlib.sha256(path.encode("utf-8")).hexdigest() for path in paths],
                }
            )
            for filepath in paths:
                metadata = self._metadata(backend, filepath)
                target_width, target_height = (int(value) for value in metadata["target_size"])
                geometry = {
                    "original_size": [int(value) for value in metadata["original_size"]],
                    "intermediary_size": [int(value) for value in metadata["intermediary_size"]],
                    "target_size": [target_width, target_height],
                    "crop_coordinates": [int(value) for value in metadata["crop_coordinates"]],
                    "aspect_ratio": float(metadata["aspect_ratio"]),
                    "interpolation": "lanczos",
                }
                requests.append(
                    DenseTargetRequest(
                        sample_id=dense_sample_id(backend_id, filepath),
                        source_fingerprint=self.source_fingerprint(backend, filepath, metadata),
                        dataset_fingerprint=dataset_fingerprint,
                        transform=geometry,
                        image=None,
                        output_size=(target_height, target_width),
                        target_parameters={"adapter_schema": 1},
                        image_loader=self.image_loader(backend, filepath, metadata),
                    )
                )
        if not requests:
            raise ValueError("enabled Sapiens2 dense preflight requires selected image samples")
        return tuple(requests)


@dataclass(frozen=True, slots=True)
class DenseTargetSet:
    targets_by_sample: Mapping[str, Mapping[DenseTask, torch.Tensor]]
    masks_by_sample: Mapping[str, Mapping[DenseTask, torch.Tensor]]
    cache_hit_rate: float
    sample_count: int
    target_count: int


class _DenseProgress:
    def __init__(self, *, task: DenseTask, total: int, clock: Callable[[], float]) -> None:
        self.task = task
        self.total = total
        self.clock = clock
        self.started_at = clock()
        self.current = 0
        self.hits = 0

    def advance(self, *, hit: bool) -> None:
        self.current += 1
        self.hits += int(hit)

    def snapshot(self) -> dict:
        elapsed = max(0.0, self.clock() - self.started_at)
        rate = self.current / elapsed if elapsed > 0 else 0.0
        return {
            "task": self.task.value,
            "current": self.current,
            "total": self.total,
            "rate": rate,
            "eta_seconds": max(0.0, (self.total - self.current) / rate) if rate > 0 else 0.0,
            "cache_hit_rate": self.hits / self.current if self.current else 0.0,
        }


class DenseTargetPreflight:
    """Build and strictly verify every enabled dense target before training begins."""

    def __init__(
        self,
        *,
        cache: AtomicTensorCache,
        teacher_manager,
        tasks: Sequence[DenseTask | str],
        accelerator=None,
        asset_specs: Mapping[str, Sapiens2DenseAssetSpec] | None = None,
        heartbeat_callback: Callable[[dict], None] | None = None,
        heartbeat_interval: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
        local_files_only: bool = False,
    ) -> None:
        self.cache = cache
        self.teacher_manager = teacher_manager
        self.tasks = tuple(DenseTask(task) for task in tasks)
        if len(self.tasks) != len(set(self.tasks)):
            raise ValueError("Sapiens2 dense preflight tasks must be unique")
        supplied_assets = asset_specs or SAPIENS2_DENSE_1B_ASSETS
        self.asset_specs = {DenseTask(task): spec for task, spec in supplied_assets.items()}
        if any(task not in self.asset_specs for task in self.tasks):
            raise ValueError("every dense preflight task requires an exact Sapiens2 1B asset spec")
        if any(self.asset_specs[task].task != task.value for task in self.tasks):
            raise ValueError("dense preflight asset task does not match its configured task")
        self.accelerator = accelerator
        self.heartbeat_callback = heartbeat_callback
        self.heartbeat_interval = heartbeat_interval
        self.clock = clock
        self.local_files_only = local_files_only

    def cache_key(self, task: DenseTask | str, request: DenseTargetRequest) -> AuxiliaryCacheKey:
        task = DenseTask(task)
        spec = self.asset_specs[task]
        transform = dict(request.transform)
        transform.update(
            {
                "dataset_fingerprint": request.dataset_fingerprint,
                "task": task.value,
                "teacher_preprocess": Sapiens2DensePreprocessSpec(task).cache_identity(),
                "output_size": list(request.output_size),
                "target_parameters": dict(request.target_parameters),
            }
        )
        return AuxiliaryCacheKey(
            source_fingerprint=request.source_fingerprint,
            transform=transform,
            teacher_repo=spec.repo_id,
            teacher_revision=spec.revision,
            feature_layer=f"dense_target:{task.value}",
            schema_version=DENSE_TARGET_CACHE_SCHEMA_VERSION,
        )

    def _is_main_process(self) -> bool:
        return self.accelerator is None or bool(getattr(self.accelerator, "is_main_process", True))

    def _barrier(self) -> None:
        if self.accelerator is None:
            return
        wait = getattr(self.accelerator, "wait_for_everyone", None)
        if not callable(wait):
            raise TypeError("dense target accelerator must provide wait_for_everyone()")
        wait()

    def _device(self) -> torch.device:
        return getattr(
            self.accelerator,
            "device",
            torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        )

    def _write_status_marker(self, sample_count: int) -> None:
        marker = {
            "schema_version": 1,
            "sample_count": sample_count,
            "tasks": {
                task.value: {
                    "revision": self.asset_specs[task].revision,
                    "target_count": sample_count,
                }
                for task in self.tasks
            },
        }
        self.cache.root.mkdir(parents=True, exist_ok=True)
        destination = self.cache.root / ".sapiens2_dense_status.json"
        temporary = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
        try:
            with temporary.open("w", encoding="utf-8") as handle:
                json.dump(marker, handle, sort_keys=True, separators=(",", ":"))
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.chmod(temporary, 0o600)
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)

    @staticmethod
    def _stored_target(task: DenseTask, target: torch.Tensor, request: DenseTargetRequest) -> torch.Tensor:
        if not torch.is_tensor(target):
            raise TypeError(f"Sapiens2 {task.value} teacher did not return a tensor target")
        expected_rank = 3 if task is DenseTask.SEG else 4
        if target.ndim != expected_rank or target.shape[0] != 1:
            raise ValueError(f"Sapiens2 {task.value} teacher returned an invalid target batch shape")
        stored = target[0].detach().to(device="cpu").contiguous()
        DenseTargetPreflight._validate_stored_target(task, stored, request)
        return stored.requires_grad_(False)

    @staticmethod
    def _validate_stored_target(task: DenseTask, target: torch.Tensor, request: DenseTargetRequest) -> None:
        adapter = DENSE_TASK_ADAPTERS[task]
        if task is DenseTask.SEG:
            if target.ndim != 2 or tuple(target.shape) != request.output_size or target.dtype != torch.int64:
                raise ValueError("cached Sapiens2 segmentation target has invalid shape or dtype")
            batched = target.unsqueeze(0)
        else:
            expected = (adapter.contract.channels, *request.output_size)
            if tuple(target.shape) != expected or not target.is_floating_point():
                raise ValueError(f"cached Sapiens2 {task.value} target has invalid shape or dtype")
            batched = target.unsqueeze(0)
        valid = adapter.valid_mask(batched)
        if not bool(valid.any()):
            raise ValueError(f"cached Sapiens2 {task.value} target contains no valid pixels")

    @staticmethod
    def _mask_for(task: DenseTask, target: torch.Tensor) -> torch.Tensor:
        batched = target.unsqueeze(0)
        return DENSE_TASK_ADAPTERS[task].valid_mask(batched)[0].detach().cpu().requires_grad_(False)

    def prepare(self, requests: Sequence[DenseTargetRequest]) -> DenseTargetSet:
        requests = tuple(requests)
        if self.tasks and not requests:
            raise ValueError("enabled Sapiens2 dense preflight requires at least one selected sample")
        sample_ids = [request.sample_id for request in requests]
        if len(sample_ids) != len(set(sample_ids)):
            raise ValueError("dense target sample IDs must be unique")
        targets = {sample_id: {} for sample_id in sample_ids}
        masks = {sample_id: {} for sample_id in sample_ids}
        total_hits = 0
        total_targets = len(requests) * len(self.tasks)

        for task in self.tasks:
            keys = [(request, self.cache_key(task, request)) for request in requests]
            progress = _DenseProgress(task=task, total=len(keys), clock=self.clock)
            heartbeat = ProgressHeartbeat(
                "sapiens2_dense_target_precompute",
                self.heartbeat_callback,
                interval=self.heartbeat_interval,
                clock=self.clock,
                payload_factory=progress.snapshot,
            )
            teacher = None
            production_error = None
            initial = {}
            with heartbeat:
                try:
                    if self._is_main_process():
                        for request, key in keys:
                            cached, _ = self.cache.read_for_rebuild(key)
                            try:
                                if cached is not None:
                                    self._validate_stored_target(task, cached, request)
                            except ValueError:
                                cached = None
                            initial[key.digest] = cached
                        missing = [(request, key) for request, key in keys if initial[key.digest] is None]
                        if missing:
                            teacher = self.teacher_manager.load(
                                spec=self.asset_specs[task],
                                device=self._device(),
                                local_files_only=self.local_files_only,
                            )
                        for request, key in keys:
                            cached = initial[key.digest]
                            hit = cached is not None
                            if cached is None:
                                produced = teacher.target(request.load_image(), output_size=request.output_size)
                                cached = self._stored_target(task, produced, request)
                                self.cache.write(key, cached)
                            total_hits += int(hit)
                            progress.advance(hit=hit)
                except BaseException as exc:
                    production_error = exc
                finally:
                    if teacher is not None or getattr(self.teacher_manager, "teacher", None) is not None:
                        self.teacher_manager.unload()
                    if getattr(self.teacher_manager, "teacher", None) is not None:
                        raise RuntimeError("Sapiens2 dense teacher remained resident after target precompute")

                self._barrier()
                if production_error is not None:
                    raise RuntimeError(
                        f"Sapiens2 dense target production failed for task {task.value}"
                    ) from production_error
                for request, key in keys:
                    try:
                        target = self.cache.read(key)
                        if target is None:
                            raise RuntimeError("cache entry is absent")
                        self._validate_stored_target(task, target, request)
                    except (CacheCorruptionError, ValueError, RuntimeError) as exc:
                        raise RuntimeError(
                            f"missing cached Sapiens2 dense target for task {task.value} after distributed preflight"
                        ) from exc
                    targets[request.sample_id][task] = target.detach().requires_grad_(False)
                    masks[request.sample_id][task] = self._mask_for(task, target)
                    if not self._is_main_process():
                        total_hits += 1
                        progress.advance(hit=True)

        if self._is_main_process():
            self._write_status_marker(len(requests))
        self._barrier()
        hit_rate = total_hits / total_targets if total_targets else 1.0
        return DenseTargetSet(
            targets_by_sample=targets,
            masks_by_sample=masks,
            cache_hit_rate=hit_rate,
            sample_count=len(requests),
            target_count=total_targets,
        )


def _resize_and_pad(images: torch.Tensor, target_size: tuple[int, int]) -> torch.Tensor:
    target_height, target_width = target_size
    height, width = images.shape[-2:]
    scale = min(target_height / height, target_width / width)
    resized_height = max(1, round(height * scale))
    resized_width = max(1, round(width * scale))
    resized = F.interpolate(images, size=(resized_height, resized_width), mode="bilinear", align_corners=False)
    pad_top = (target_height - resized_height) // 2
    pad_bottom = target_height - resized_height - pad_top
    pad_left = (target_width - resized_width) // 2
    pad_right = target_width - resized_width - pad_left
    return F.pad(resized, (pad_left, pad_right, pad_top, pad_bottom))


@dataclass(slots=True)
class _DenseSavedTensorPolicy:
    gpu_budget_bytes: int
    max_retained_tensor_bytes: int = 4 * 1024 * 1024
    retained_bytes: int = 0
    offloaded_bytes: int = 0

    def retain(self, tensor_bytes: int) -> bool:
        tensor_bytes = max(0, int(tensor_bytes))
        keep = (
            tensor_bytes <= self.max_retained_tensor_bytes
            and self.retained_bytes + tensor_bytes <= self.gpu_budget_bytes
        )
        if keep:
            self.retained_bytes += tensor_bytes
        else:
            self.offloaded_bytes += tensor_bytes
        return keep


def _dense_teacher_saved_tensor_context(
    images: torch.Tensor,
    *,
    gpu_budget_mb: int = 0,
    policy: _DenseSavedTensorPolicy | None = None,
):
    """Offload frozen-teacher activations without CUDA pinned-host allocation."""
    if images.device.type == "cuda" and gpu_budget_mb <= 0:
        return torch.autograd.graph.save_on_cpu(pin_memory=False)
    if images.device.type == "cuda":
        policy = policy or _DenseSavedTensorPolicy(gpu_budget_bytes=int(gpu_budget_mb) * 1024 * 1024)

        def pack(tensor):
            if tensor.device.type != "cuda":
                return False, tensor
            tensor_bytes = tensor.numel() * tensor.element_size()
            if policy.retain(tensor_bytes):
                return False, tensor
            return True, tensor.to(device="cpu")

        def unpack(saved):
            offloaded, tensor = saved
            return tensor.to(device=images.device) if offloaded else tensor

        return torch.autograd.graph.saved_tensors_hooks(pack, unpack)
    return nullcontext()


class DenseAnchorRegularizer:
    """Run one scheduled frozen dense teacher on a differentiable decoded-x0 image."""

    def __init__(
        self,
        *,
        teacher_manager,
        tasks: Sequence[DenseTask | str] = DENSE_TASK_ORDER,
        task_weights: Mapping[str, float] | None = None,
        weight: float = 0.02,
        every_n_steps: int = SAPIENS2_DENSE_INTERVAL,
        start_step: int = 0,
        end_step: int = 0,
        decode_mode: str = "tae",
        keep_loaded: bool = False,
        saved_tensor_gpu_budget_mb: int = 0,
        teacher_input_scale: float = 1.0,
        local_files_only: bool = False,
        asset_specs: Mapping[DenseTask | str, Sapiens2DenseAssetSpec] | None = None,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.teacher_manager = teacher_manager
        self.tasks = tuple(DenseTask(task) for task in tasks)
        if not self.tasks or len(self.tasks) != len(set(self.tasks)):
            raise ValueError("dense anchor tasks must be a non-empty unique sequence")
        self.weight = float(weight)
        if self.weight < 0:
            raise ValueError("dense anchor weight must be non-negative")
        supplied_weights = task_weights or {}
        self.task_weights = {
            task: float(supplied_weights.get(task.value, supplied_weights.get(task, 1.0))) for task in self.tasks
        }
        if any(value < 0 for value in self.task_weights.values()):
            raise ValueError("dense anchor task weights must be non-negative")
        self.every_n_steps = int(every_n_steps)
        if self.every_n_steps <= 0:
            raise ValueError("dense anchor cadence must be positive")
        self.start_step = int(start_step)
        self.end_step = int(end_step)
        if self.start_step < 0 or self.end_step < 0 or (self.end_step and self.end_step < self.start_step):
            raise ValueError("dense anchor start/end steps are invalid")
        if decode_mode not in {"tae", "vae"}:
            raise ValueError("dense anchor decode_mode must be 'tae' or 'vae'")
        self.decode_mode = decode_mode
        self.keep_loaded = bool(keep_loaded)
        self.saved_tensor_gpu_budget_mb = int(saved_tensor_gpu_budget_mb)
        self.teacher_input_scale = float(teacher_input_scale)
        if not 0.25 <= self.teacher_input_scale <= 1.0:
            raise ValueError("dense anchor teacher input scale must be between 0.25 and 1.0")
        self.local_files_only = bool(local_files_only)
        supplied_assets = asset_specs or SAPIENS2_DENSE_1B_ASSETS
        self.asset_specs = {DenseTask(task): spec for task, spec in supplied_assets.items()}
        if any(task not in self.asset_specs or self.asset_specs[task].task != task.value for task in self.tasks):
            raise ValueError("every enabled dense task requires a matching exact Sapiens2 1B asset")
        self.clock = clock
        self.enabled = bool(self.weight > 0 and any(self.task_weights.values()))
        self._pending_unload: tuple[dict[str, Any], DenseTask, float] | None = None

    def close(self) -> None:
        self._pending_unload = None
        self.teacher_manager.unload()

    @staticmethod
    def _task_value(mapping: Mapping | None, task: DenseTask):
        if not isinstance(mapping, Mapping):
            return None
        value = mapping.get(task.value)
        return mapping.get(task) if value is None else value

    def _load_teacher(self, task: DenseTask, device: torch.device):
        resident = getattr(self.teacher_manager, "teacher", None)
        if resident is not None and getattr(getattr(resident, "asset", None), "task", None) != task.value:
            self.teacher_manager.unload()
        return self.teacher_manager.load(
            spec=self.asset_specs[task],
            device=device,
            local_files_only=self.local_files_only,
        )

    def _unload_after_backward(self, images: torch.Tensor, metrics: dict[str, Any], task: DenseTask) -> None:
        if self.keep_loaded:
            metrics["sapiens2_dense/unload_pending"] = 0.0
            return
        if not images.requires_grad:
            self.teacher_manager.unload()
            raise RuntimeError("decoded x0 does not require gradients for Sapiens2 dense anchoring")

        metrics["sapiens2_dense/unload_pending"] = 1.0
        backward_started = self.clock()

        def record_teacher_backward(gradient):
            metrics["sapiens2_dense/backward_seconds"] = max(0.0, self.clock() - backward_started)
            return gradient

        images.register_hook(record_teacher_backward)
        self._pending_unload = (metrics, task, backward_started)

    def finalize_after_backward(self) -> None:
        """Unload a teacher after the complete training backward, never from an autograd hook."""
        pending = self._pending_unload
        if pending is None:
            return
        self._pending_unload = None
        metrics, task, backward_started = pending
        metrics.setdefault("sapiens2_dense/backward_seconds", max(0.0, self.clock() - backward_started))
        started = self.clock()
        self.teacher_manager.unload()
        metrics["sapiens2_dense/unload_seconds"] = max(0.0, self.clock() - started)
        metrics["sapiens2_dense/unload_pending"] = 0.0
        logger.info(
            "Sapiens2 dense backward timing: task=%s backward=%.3fs unload=%.3fs",
            task.value,
            metrics["sapiens2_dense/backward_seconds"],
            metrics["sapiens2_dense/unload_seconds"],
        )

    def compute_loss(
        self,
        *,
        task: DenseTask | str,
        foundation,
        model_output: Mapping,
        prepared_batch: Mapping,
        optimizer_step: int,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        task = DenseTask(task)
        if task not in self.tasks or self.task_weights[task] <= 0:
            raise RuntimeError(f"scheduled Sapiens2 dense task {task.value} is not enabled")
        target = self._task_value(prepared_batch.get("sapiens2_dense_targets"), task)
        mask = self._task_value(prepared_batch.get("sapiens2_dense_masks"), task)
        if not torch.is_tensor(target):
            self.close()
            raise RuntimeError(f"Sapiens2 dense task {task.value} requires a cached target for every batch sample")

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

        load_started = self.clock()
        teacher = self._load_teacher(task, images.device)
        load_seconds = max(0.0, self.clock() - load_started)
        if any(parameter.requires_grad for parameter in teacher.model.parameters()):
            self.close()
            raise RuntimeError("Sapiens2 dense teacher parameters must remain frozen")

        metrics: dict[str, Any] = {
            "sapiens2_dense/running": 1.0,
            "sapiens2_dense/task_index": float(self.tasks.index(task)),
            f"sapiens2_dense/task_{task.value}": 1.0,
            "sapiens2_dense/optimizer_step": float(optimizer_step),
            "sapiens2_dense/weight": self.weight,
            f"sapiens2_dense/{task.value}_weight": self.task_weights[task],
            "sapiens2_dense/cache_hit_rate": float(prepared_batch.get("sapiens2_dense_cache_hit_rate", 1.0)),
            "sapiens2_dense/decode_seconds": decode_seconds,
            "sapiens2_dense/load_seconds": load_seconds,
            "sapiens2_dense/unload_seconds": 0.0,
            "sapiens2_dense/saved_tensor_cpu_offload": float(images.device.type == "cuda"),
        }
        try:
            teacher_started = self.clock()
            saved_tensor_policy = None
            if self.saved_tensor_gpu_budget_mb > 0:
                saved_tensor_policy = _DenseSavedTensorPolicy(
                    gpu_budget_bytes=self.saved_tensor_gpu_budget_mb * 1024 * 1024
                )
            saved_tensor_context = _dense_teacher_saved_tensor_context(
                images,
                gpu_budget_mb=self.saved_tensor_gpu_budget_mb,
                policy=saved_tensor_policy,
            )
            with saved_tensor_context:
                prediction = teacher.prediction(
                    images,
                    output_size=tuple(target.shape[-2:]),
                    input_scale=self.teacher_input_scale,
                )
            metrics["sapiens2_dense/teacher_seconds"] = max(0.0, self.clock() - teacher_started)
            if saved_tensor_policy is not None:
                metrics["sapiens2_dense/saved_tensor_gpu_mb"] = saved_tensor_policy.retained_bytes / (1024 * 1024)
                metrics["sapiens2_dense/saved_tensor_cpu_mb"] = saved_tensor_policy.offloaded_bytes / (1024 * 1024)
            loss_started = self.clock()
            raw_loss = DENSE_TASK_ADAPTERS[task].loss(prediction, target, mask=mask)
            metrics["sapiens2_dense/loss_seconds"] = max(0.0, self.clock() - loss_started)
            loss = raw_loss * self.weight * self.task_weights[task]
        except BaseException:
            self.close()
            raise
        if not torch.isfinite(loss):
            self.close()
            raise FloatingPointError(f"Sapiens2 dense {task.value} loss is non-finite")

        metrics[f"sapiens2_dense/{task.value}_raw_loss"] = float(raw_loss.detach())
        metrics[f"sapiens2_dense/{task.value}_loss"] = float(loss.detach())
        allocated_mb = reserved_mb = 0.0
        if images.device.type == "cuda" and torch.cuda.is_available():
            allocated_mb = float(torch.cuda.max_memory_allocated(images.device) / (1024 * 1024))
            reserved_mb = float(torch.cuda.max_memory_reserved(images.device) / (1024 * 1024))
        metrics["sapiens2_dense/peak_allocated_mb"] = allocated_mb
        metrics["sapiens2_dense/peak_reserved_mb"] = reserved_mb
        logger.info(
            "Sapiens2 dense forward timing: task=%s decode=%.3fs load=%.3fs teacher=%.3fs loss=%.3fs "
            "saved_gpu=%.1fMiB saved_cpu=%.1fMiB",
            task.value,
            decode_seconds,
            load_seconds,
            metrics.get("sapiens2_dense/teacher_seconds", 0.0),
            metrics.get("sapiens2_dense/loss_seconds", 0.0),
            metrics.get("sapiens2_dense/saved_tensor_gpu_mb", 0.0),
            metrics.get("sapiens2_dense/saved_tensor_cpu_mb", 0.0),
        )
        self._unload_after_backward(images, metrics, task)
        return loss, metrics


class Sapiens2AnchorCoordinator:
    """Dispatch identity and rotating dense anchors through one collision-safe queue."""

    def __init__(self, *, identity_regularizer=None, dense_regularizer: DenseAnchorRegularizer | None = None) -> None:
        self.identity_regularizer = identity_regularizer
        self.dense_regularizer = dense_regularizer
        tasks = []
        if identity_regularizer is not None and identity_regularizer.enabled:
            tasks.append(
                PeriodicAuxiliary(
                    "sapiens2_identity",
                    identity_regularizer.every_n_steps,
                    SAPIENS2_IDENTITY_PRIORITY,
                    start_step=identity_regularizer.start_step,
                    end_step=identity_regularizer.end_step,
                )
            )
        if dense_regularizer is not None and dense_regularizer.enabled:
            tasks.append(
                PeriodicAuxiliary(
                    "sapiens2_dense",
                    dense_regularizer.every_n_steps,
                    SAPIENS2_DENSE_PRIORITY,
                    variants=tuple(task.value for task in dense_regularizer.tasks),
                    start_step=dense_regularizer.start_step,
                    end_step=dense_regularizer.end_step,
                )
            )
        self.schedule = AuxiliarySchedule(tasks, max_events_per_step=1)
        self.enabled = bool(tasks)

    def state_dict(self) -> dict:
        return {"schema_version": 1, "schedule": self.schedule.state_dict()}

    def load_state_dict(self, state: Mapping) -> None:
        if not isinstance(state, Mapping) or state.get("schema_version") != 1:
            raise ValueError("unsupported Sapiens2 anchor coordinator state")
        schedule_state = state.get("schedule")
        if isinstance(schedule_state, Mapping):
            expected_tasks = self.schedule.state_dict()["tasks"]
            stored_tasks = schedule_state.get("tasks")
            if stored_tasks != expected_tasks and isinstance(stored_tasks, list) and len(stored_tasks) == len(expected_tasks):
                def without_variants(task):
                    return {key: value for key, value in task.items() if key != "variants"}

                if all(
                    isinstance(stored, Mapping) and without_variants(stored) == without_variants(expected)
                    for stored, expected in zip(stored_tasks, expected_tasks)
                ):
                    schedule_state = dict(schedule_state)
                    schedule_state["tasks"] = expected_tasks
                    allowed_variants = {
                        task["name"]: set(task.get("variants", ())) for task in expected_tasks
                    }
                    schedule_state["pending_events"] = [
                        dict(event)
                        for event in schedule_state.get("pending_events", ())
                        if event.get("variant") is None
                        or event.get("variant") in allowed_variants.get(event.get("name"), set())
                    ]
                    logger.info("Migrated resumed Sapiens2 dense task rotation to the current enabled task selection.")
        self.schedule.load_state_dict(schedule_state)

    def load_legacy_identity_state(self, state: Mapping) -> None:
        legacy_schedule = state.get("schedule") if isinstance(state, Mapping) else None
        if not isinstance(legacy_schedule, Mapping):
            raise ValueError("legacy identity anchor state is malformed")
        last_step = legacy_schedule.get("last_optimizer_step")
        current = self.schedule.state_dict()
        current["last_optimizer_step"] = last_step
        self.schedule.load_state_dict(current)

    def finalize_after_backward(self) -> None:
        if self.identity_regularizer is not None:
            self.identity_regularizer.finalize_after_backward()
        if self.dense_regularizer is not None:
            self.dense_regularizer.finalize_after_backward()

    def compute_loss(
        self,
        *,
        foundation,
        model_output: Mapping,
        prepared_batch: Mapping,
        global_step: int,
        optimizer_step_boundary: bool,
    ) -> tuple[torch.Tensor | None, dict[str, Any]]:
        optimizer_step = int(global_step) + 1
        events = self.schedule.due_events(
            optimizer_step,
            optimizer_step_completed=bool(optimizer_step_boundary),
        )
        if not events:
            return None, {
                "sapiens2_anchor/running": 0.0,
                "sapiens2_anchor/optimizer_step": float(optimizer_step),
                "sapiens2_anchor/pending_events": float(len(self.schedule.pending_events)),
            }
        event = events[0]
        if event.name == "sapiens2_identity":
            if self.dense_regularizer is not None:
                self.dense_regularizer.close()
            loss, metrics = self.identity_regularizer.compute_loss(
                foundation=foundation,
                model_output=model_output,
                prepared_batch=prepared_batch,
                global_step=global_step,
                optimizer_step_boundary=optimizer_step_boundary,
                event_due=True,
            )
        elif event.name == "sapiens2_dense" and event.variant is not None:
            if self.identity_regularizer is not None:
                self.identity_regularizer.teacher.offload()
            loss, metrics = self.dense_regularizer.compute_loss(
                task=DenseTask(event.variant),
                foundation=foundation,
                model_output=model_output,
                prepared_batch=prepared_batch,
                optimizer_step=optimizer_step,
            )
        else:
            raise RuntimeError(f"unknown Sapiens2 auxiliary event {event.name!r}")
        if metrics is None:
            metrics = {}
        elif not isinstance(metrics, dict):
            metrics = dict(metrics)
        metrics.update(
            {
                "sapiens2_anchor/running": 1.0,
                "sapiens2_anchor/event_due_step": float(event.due_step),
                "sapiens2_anchor/event_lag_steps": float(optimizer_step - event.due_step),
                "sapiens2_anchor/event_identity": float(event.name == "sapiens2_identity"),
                "sapiens2_anchor/event_dense": float(event.name == "sapiens2_dense"),
                "sapiens2_anchor/pending_events": float(len(self.schedule.pending_events)),
            }
        )
        return loss, metrics

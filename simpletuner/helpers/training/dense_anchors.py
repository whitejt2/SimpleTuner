"""Typed output and loss contracts for official Sapiens2 1B dense teachers."""

from __future__ import annotations

import gc
import time
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import torch
import torch.nn.functional as F

from simpletuner.helpers.training.auxiliary_cache import (
    AuxiliaryCacheKey,
    AtomicTensorCache,
    CacheCorruptionError,
    ProgressHeartbeat,
)
from simpletuner.helpers.training.sapiens2 import SAPIENS2_DENSE_1B_ASSETS, Sapiens2DenseAssetSpec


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
        prediction = self._resize_prediction(prediction, target_size)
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
        prediction = self._resize_prediction(self.extract(output), output_size)
        if self.task is DenseTask.SEG:
            return prediction.argmax(dim=1).to(dtype=torch.long)
        return prediction

    def _resize_prediction(self, prediction: torch.Tensor, target_size: tuple[int, int]) -> torch.Tensor:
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
        if callable(enable_checkpointing):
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
        self.model.to(device=device, dtype=torch.bfloat16)
        return self

    def offload(self) -> None:
        self.model.to(device="cpu")

    def preprocess(self, images: torch.Tensor) -> torch.Tensor:
        if not torch.is_tensor(images) or images.ndim != 4 or images.shape[1] != 3:
            raise ValueError("Sapiens2 dense inputs must be BCHW tensors with three RGB channels.")
        if images.is_floating_point():
            prepared = images.to(device=self.device, dtype=self.dtype)
        else:
            prepared = images.to(device=self.device, dtype=self.dtype) / 255.0
        if not torch.isfinite(prepared).all():
            raise ValueError("Sapiens2 dense input contains non-finite pixels.")
        if self.preprocess_spec.do_pad:
            prepared = _resize_and_pad(prepared, self.preprocess_spec.size)
        elif tuple(prepared.shape[-2:]) != self.preprocess_spec.size:
            prepared = F.interpolate(
                prepared,
                size=self.preprocess_spec.size,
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


class Sapiens2DenseTeacherManager:
    """Load exactly one official Sapiens2 1B dense teacher at a time."""

    def __init__(
        self,
        *,
        cache_dir: Path | str,
        model_loader: Callable | None = None,
        processor_loader: Callable | None = None,
        cache_clearer: Callable[[], None] | None = None,
    ) -> None:
        self.cache_dir = Path(cache_dir).expanduser()
        self.model_loader = model_loader or self._load_model
        self.processor_loader = processor_loader or self._load_processor
        self.cache_clearer = cache_clearer or self._clear_accelerator_cache
        self.teacher: Sapiens2DenseTeacher | None = None

    @staticmethod
    def _load_model(repo_id: str, **kwargs):
        from transformers import AutoModel

        return AutoModel.from_pretrained(repo_id, **kwargs)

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
                raise RuntimeError("unload the resident Sapiens2 dense teacher before loading another task")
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
            model = self.model_loader(spec.repo_id, **kwargs, dtype=torch.bfloat16)
            model.eval().requires_grad_(False).to(device=device, dtype=torch.bfloat16)
            self.teacher = Sapiens2DenseTeacher(model, spec, preprocess_spec)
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
            del teacher
            gc.collect()
            self.cache_clearer()


@dataclass(frozen=True, slots=True)
class DenseTargetRequest:
    sample_id: str
    source_fingerprint: str
    dataset_fingerprint: str
    transform: Mapping
    image: torch.Tensor
    output_size: tuple[int, int]
    target_parameters: Mapping

    def __post_init__(self) -> None:
        for name in ("sample_id", "source_fingerprint", "dataset_fingerprint"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        if not isinstance(self.transform, Mapping) or not isinstance(self.target_parameters, Mapping):
            raise TypeError("dense target transform and target_parameters must be mappings")
        if not torch.is_tensor(self.image):
            raise TypeError("dense target source image must be a tensor")
        if self.image.ndim != 4 or self.image.shape[0] != 1 or self.image.shape[1] != 3:
            raise ValueError("dense target source image must have shape 1x3xHxW")
        if (
            len(self.output_size) != 2
            or any(isinstance(value, bool) or not isinstance(value, int) or value <= 0 for value in self.output_size)
        ):
            raise ValueError("dense target output_size must contain two positive integers")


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
                                produced = teacher.target(request.image, output_size=request.output_size)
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

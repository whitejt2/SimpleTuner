"""Typed output and loss contracts for official Sapiens2 1B dense teachers."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Mapping

import torch
import torch.nn.functional as F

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

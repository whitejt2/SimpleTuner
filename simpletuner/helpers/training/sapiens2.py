"""Frozen Sapiens2 1B teacher assets and lifecycle management."""

from __future__ import annotations

import gc
import re
import threading
import time
from contextlib import AbstractContextManager
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping

import torch
import torch.nn.functional as F


SAPIENS2_PRETRAIN_1B_REPO = "facebook/sapiens2-pretrain-1b"
SAPIENS2_PRETRAIN_1B_REVISION = "267ee98834051d5a25ccef32bddbe9748f701c28"
SAPIENS2_CACHE_IDENTITY_SCHEMA_VERSION = 1
_PINNED_REVISION_PATTERN = re.compile(r"^[0-9a-f]{40}$")


@dataclass(frozen=True, slots=True)
class Sapiens2PreprocessSpec:
    """Tensor preprocessing contract published with the 1B pretrain model."""

    size: tuple[int, int] = (1024, 768)
    mean: tuple[float, float, float] = (0.485, 0.456, 0.406)
    std: tuple[float, float, float] = (0.229, 0.224, 0.225)
    rescale_factor: float = 1 / 255
    interpolation: str = "bilinear"

    @classmethod
    def from_processor(cls, processor) -> "Sapiens2PreprocessSpec":
        size = getattr(processor, "size", None)
        if isinstance(size, Mapping):
            resolved_size = (size.get("height"), size.get("width"))
        elif hasattr(size, "height") and hasattr(size, "width"):
            resolved_size = (size.height, size.width)
        else:
            resolved_size = None
        candidate = {
            "size": resolved_size,
            "mean": tuple(getattr(processor, "image_mean", ())),
            "std": tuple(getattr(processor, "image_std", ())),
            "rescale_factor": getattr(processor, "rescale_factor", None),
            "do_resize": getattr(processor, "do_resize", None),
            "do_rescale": getattr(processor, "do_rescale", None),
            "do_normalize": getattr(processor, "do_normalize", None),
            "resample": getattr(processor, "resample", None),
        }
        expected = cls()
        matches = (
            candidate["size"] == expected.size
            and candidate["mean"] == expected.mean
            and candidate["std"] == expected.std
            and candidate["rescale_factor"] == expected.rescale_factor
            and candidate["do_resize"] is True
            and candidate["do_rescale"] is True
            and candidate["do_normalize"] is True
            and candidate["resample"] == 2
        )
        if not matches:
            raise ValueError(
                "Sapiens2 preprocessing metadata does not match the pinned pretrain 1B contract."
            )
        return expected

    def cache_identity(self) -> dict:
        return {
            "size": list(self.size),
            "mean": list(self.mean),
            "std": list(self.std),
            "rescale_factor": self.rescale_factor,
            "interpolation": self.interpolation,
        }


@dataclass(frozen=True, slots=True)
class Sapiens2AssetSpec:
    """Exact Hub identity for the supported Sapiens2 identity teacher."""

    repo_id: str = SAPIENS2_PRETRAIN_1B_REPO
    revision: str = SAPIENS2_PRETRAIN_1B_REVISION

    def __post_init__(self) -> None:
        if self.repo_id != SAPIENS2_PRETRAIN_1B_REPO:
            raise ValueError(
                f"The identity teacher must use {SAPIENS2_PRETRAIN_1B_REPO}; "
                "task and size substitution is not supported."
            )
        if not isinstance(self.revision, str) or not _PINNED_REVISION_PATTERN.fullmatch(self.revision):
            raise ValueError("Sapiens2 revision must be a pinned 40-character lowercase commit SHA.")

    def cache_identity(self, preprocess: Sapiens2PreprocessSpec) -> dict:
        return {
            "schema_version": SAPIENS2_CACHE_IDENTITY_SCHEMA_VERSION,
            "repo_id": self.repo_id,
            "revision": self.revision,
            "preprocess": preprocess.cache_identity(),
        }


class _OperationHeartbeat(AbstractContextManager):
    def __init__(
        self,
        operation: str,
        callback: Callable[[dict], None] | None,
        interval: float,
        clock: Callable[[], float],
    ) -> None:
        if interval <= 0:
            raise ValueError("heartbeat interval must be positive")
        self.operation = operation
        self.callback = callback
        self.interval = float(interval)
        self.clock = clock
        self._started_at = 0.0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _emit(self) -> None:
        if self.callback is None:
            return
        self.callback(
            {
                "operation": self.operation,
                "elapsed_seconds": max(0.0, self.clock() - self._started_at),
            }
        )

    def _run(self) -> None:
        while not self._stop.wait(self.interval):
            self._emit()

    def __enter__(self):
        self._started_at = self.clock()
        self._emit()
        if self.callback is not None:
            self._thread = threading.Thread(
                target=self._run,
                name=f"{self.operation}-heartbeat",
                daemon=True,
            )
            self._thread.start()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=max(1.0, self.interval * 2))
        self._emit()
        return False


class Sapiens2PretrainTeacher:
    """Frozen model wrapper with differentiable tensor preprocessing."""

    def __init__(
        self,
        model: torch.nn.Module,
        asset: Sapiens2AssetSpec,
        preprocess_spec: Sapiens2PreprocessSpec,
    ) -> None:
        self.model = model
        self.asset = asset
        self.preprocess_spec = preprocess_spec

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

    @property
    def cache_identity(self) -> dict:
        return self.asset.cache_identity(self.preprocess_spec)

    def to(self, device: torch.device | str) -> "Sapiens2PretrainTeacher":
        self.model.to(device=device, dtype=torch.bfloat16)
        return self

    def offload(self) -> None:
        self.model.to(device="cpu")

    def preprocess(self, images: torch.Tensor) -> torch.Tensor:
        if not torch.is_tensor(images) or images.ndim != 4 or images.shape[1] != 3:
            raise ValueError("Sapiens2 inputs must be BCHW tensors with three RGB channels.")
        if images.is_floating_point():
            prepared = images.to(device=self.device, dtype=self.dtype)
        else:
            prepared = images.to(device=self.device, dtype=self.dtype) * self.preprocess_spec.rescale_factor
        if tuple(prepared.shape[-2:]) != self.preprocess_spec.size:
            prepared = F.interpolate(
                prepared,
                size=self.preprocess_spec.size,
                mode=self.preprocess_spec.interpolation,
                align_corners=False,
            )
        mean = torch.tensor(self.preprocess_spec.mean, device=prepared.device, dtype=prepared.dtype).view(1, 3, 1, 1)
        std = torch.tensor(self.preprocess_spec.std, device=prepared.device, dtype=prepared.dtype).view(1, 3, 1, 1)
        return (prepared - mean) / std

    def features(self, images: torch.Tensor, *, preprocessed: bool = False) -> torch.Tensor:
        pixel_values = images if preprocessed else self.preprocess(images)
        output = self.model(pixel_values=pixel_values)
        selected = getattr(output, "last_hidden_state", None)
        if selected is None:
            feature_maps = getattr(output, "feature_maps", None)
            if feature_maps:
                selected = feature_maps[-1]
        if selected is None and isinstance(output, (tuple, list)) and output:
            selected = output[0]
        if not torch.is_tensor(selected):
            raise TypeError("Sapiens2 pretrain 1B did not return tensor features.")
        return selected


class Sapiens2TeacherManager:
    """Own at most one exact Sapiens2 pretrain teacher."""

    def __init__(
        self,
        *,
        cache_dir: Path | str,
        model_loader: Callable | None = None,
        processor_loader: Callable | None = None,
        heartbeat_callback: Callable[[dict], None] | None = None,
        heartbeat_interval: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
        cache_clearer: Callable[[], None] | None = None,
    ) -> None:
        self.cache_dir = Path(cache_dir).expanduser()
        self.model_loader = model_loader or self._load_model
        self.processor_loader = processor_loader or self._load_processor
        self.heartbeat_callback = heartbeat_callback
        self.heartbeat_interval = heartbeat_interval
        self.clock = clock
        self.cache_clearer = cache_clearer or self._clear_accelerator_cache
        self._teacher: Sapiens2PretrainTeacher | None = None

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

    @property
    def teacher(self) -> Sapiens2PretrainTeacher | None:
        return self._teacher

    def operation_heartbeat(self, operation: str) -> _OperationHeartbeat:
        return _OperationHeartbeat(
            operation,
            self.heartbeat_callback,
            self.heartbeat_interval,
            self.clock,
        )

    def load(
        self,
        *,
        spec: Sapiens2AssetSpec | None = None,
        device: torch.device | str,
        local_files_only: bool = False,
    ) -> Sapiens2PretrainTeacher:
        requested = spec or Sapiens2AssetSpec()
        if self._teacher is not None:
            if self._teacher.asset != requested:
                raise RuntimeError("unload the resident Sapiens2 teacher before loading a different revision.")
            return self._teacher.to(device)

        self.cache_dir.mkdir(parents=True, exist_ok=True)
        shared_kwargs = {
            "revision": requested.revision,
            "cache_dir": str(self.cache_dir),
            "local_files_only": local_files_only,
        }
        try:
            with self.operation_heartbeat("sapiens2_teacher_load"):
                processor = self.processor_loader(requested.repo_id, **shared_kwargs)
                preprocess_spec = Sapiens2PreprocessSpec.from_processor(processor)
                model = self.model_loader(
                    requested.repo_id,
                    **shared_kwargs,
                    dtype=torch.bfloat16,
                )
                model.eval().requires_grad_(False).to(device=device, dtype=torch.bfloat16)
        except Exception as exc:
            raise RuntimeError(
                f"Could not load {requested.repo_id} at pinned revision {requested.revision} "
                f"from cache {self.cache_dir}. Verify Hub access, free disk space, and the configured revision."
            ) from exc

        self._teacher = Sapiens2PretrainTeacher(model, requested, preprocess_spec)
        return self._teacher

    def offload(self) -> None:
        if self._teacher is not None:
            self._teacher.offload()

    def unload(self) -> None:
        teacher = self._teacher
        self._teacher = None
        if teacher is not None:
            teacher.offload()
            del teacher
            gc.collect()
            self.cache_clearer()

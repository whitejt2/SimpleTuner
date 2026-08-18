"""Frozen Sapiens2 1B teacher assets and lifecycle management."""

from __future__ import annotations

import gc
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping

import torch
import torch.nn.functional as F

from simpletuner.helpers.training.auxiliary_cache import ProgressHeartbeat


SAPIENS2_PRETRAIN_1B_REPO = "facebook/sapiens2-pretrain-1b"
SAPIENS2_PRETRAIN_1B_REVISION = "267ee98834051d5a25ccef32bddbe9748f701c28"
SAPIENS2_DENSE_1B_REPOSITORIES = {
    "pose": "facebook/sapiens2-pose-1b",
    "seg": "facebook/sapiens2-seg-1b",
    "normal": "facebook/sapiens2-normal-1b",
    "pointmap": "facebook/sapiens2-pointmap-1b",
    "matting": "facebook/sapiens2-matting-1b",
}
SAPIENS2_DENSE_1B_REVISIONS = {
    "pose": "f5fed8b97b99698d5eea1d14ff0855d0b4c3f000",
    "seg": "60cf0b3584d68dccca9adb3b59677b72a5611378",
    "normal": "3480505c6690732dfdc91e7078213dba14844ab3",
    "pointmap": "54215eb82a4d9cbeabdc5c2c2e1b09086212e6f1",
    "matting": "88b79074a58a0e2bb5befc00a237488c43cd94da",
}
SAPIENS2_CACHE_IDENTITY_SCHEMA_VERSION = 1
_PINNED_REVISION_PATTERN = re.compile(r"^[0-9a-f]{40}$")
SAPIENS2_PRECISIONS = frozenset({"auto", "bf16", "nf4-bnb", "fp8-torchao"})


def resolve_sapiens2_precision(precision: str, device: torch.device | str) -> str:
    precision = str(precision).strip().lower()
    if precision not in SAPIENS2_PRECISIONS:
        raise ValueError("Sapiens2 precision must be 'auto', 'bf16', 'nf4-bnb', or 'fp8-torchao'")
    device = torch.device(device)
    if precision != "auto":
        return precision
    if device.type != "cuda" or not torch.cuda.is_available():
        return "bf16"
    total_memory = torch.cuda.get_device_properties(device).total_memory
    return "nf4-bnb" if total_memory < 20 * 1024**3 else "bf16"


def sapiens2_model_load_kwargs(precision: str, device: torch.device | str) -> dict:
    resolved = resolve_sapiens2_precision(precision, device)
    if resolved == "bf16":
        return {"dtype": torch.bfloat16}
    if resolved == "fp8-torchao":
        from torchao.quantization import Float8DynamicActivationFloat8WeightConfig
        from transformers import TorchAoConfig

        return {
            "dtype": torch.bfloat16,
            "device_map": {"": str(torch.device(device))},
            "quantization_config": TorchAoConfig(Float8DynamicActivationFloat8WeightConfig()),
        }
    from transformers import BitsAndBytesConfig

    return {
        "dtype": torch.bfloat16,
        "device_map": {"": str(torch.device(device))},
        "quantization_config": BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        ),
    }


def place_sapiens2_model(model, device: torch.device | str):
    quantizer = getattr(model, "hf_quantizer", None)
    quantization_config = getattr(quantizer, "quantization_config", None)
    quantization_method = str(getattr(quantization_config, "quant_method", "")).lower()
    if getattr(model, "is_loaded_in_4bit", False) or "torchao" in quantization_method:
        return model.to(device=device)
    return model.to(device=device, dtype=torch.bfloat16)


@dataclass(frozen=True, slots=True)
class Sapiens2AssetInventory:
    """Public-safe size and completeness summary for one pinned cached snapshot."""

    expected_bytes: int | None
    actual_bytes: int
    file_count: int
    complete: bool
    cached_files: tuple[str, ...]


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


@dataclass(frozen=True, slots=True)
class Sapiens2DenseAssetSpec:
    """Exact official Hub identity for one supported Sapiens2 1B dense teacher."""

    task: str
    repo_id: str
    revision: str

    def __post_init__(self) -> None:
        if self.task not in SAPIENS2_DENSE_1B_REPOSITORIES:
            valid = ", ".join(SAPIENS2_DENSE_1B_REPOSITORIES)
            raise ValueError(f"Unknown Sapiens2 dense task {self.task!r}; expected one of: {valid}.")
        expected_repo = SAPIENS2_DENSE_1B_REPOSITORIES[self.task]
        if self.repo_id != expected_repo:
            if self.repo_id in SAPIENS2_DENSE_1B_REPOSITORIES.values():
                raise ValueError(
                    f"Sapiens2 dense asset {self.repo_id} does not match task {self.task}; "
                    f"expected {expected_repo}."
                )
            raise ValueError(
                f"Sapiens2 dense task {self.task} must use the exact official Sapiens2 1B "
                f"repository {expected_repo}."
            )
        if not isinstance(self.revision, str) or not _PINNED_REVISION_PATTERN.fullmatch(self.revision):
            raise ValueError("Sapiens2 dense revision must be a pinned 40-character lowercase commit SHA.")

    def cache_identity(self, preprocess: Sapiens2PreprocessSpec) -> dict:
        return {
            "schema_version": SAPIENS2_CACHE_IDENTITY_SCHEMA_VERSION,
            "task": self.task,
            "repo_id": self.repo_id,
            "revision": self.revision,
            "preprocess": preprocess.cache_identity(),
        }


SAPIENS2_DENSE_1B_ASSETS = {
    task: Sapiens2DenseAssetSpec(task=task, repo_id=repo_id, revision=SAPIENS2_DENSE_1B_REVISIONS[task])
    for task, repo_id in SAPIENS2_DENSE_1B_REPOSITORIES.items()
}


def scaled_sapiens2_size(size: tuple[int, int], input_scale: float = 1.0) -> tuple[int, int]:
    """Scale an official Sapiens2 input size while retaining patch alignment."""

    scale = float(input_scale)
    if not 0.125 <= scale <= 1.0:
        raise ValueError("Sapiens2 teacher input scale must be between 0.125 and 1.0")
    patch_alignment = 16
    return tuple(
        max(patch_alignment, int(round(dimension * scale / patch_alignment)) * patch_alignment)
        for dimension in size
    )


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

    @property
    def cache_identity(self) -> dict:
        return self.asset.cache_identity(self.preprocess_spec)

    def to(self, device: torch.device | str) -> "Sapiens2PretrainTeacher":
        place_sapiens2_model(self.model, device)
        return self

    def offload(self) -> None:
        self.model.to(device="cpu")

    def preprocess(self, images: torch.Tensor, *, input_scale: float = 1.0) -> torch.Tensor:
        if not torch.is_tensor(images) or images.ndim != 4 or images.shape[1] != 3:
            raise ValueError("Sapiens2 inputs must be BCHW tensors with three RGB channels.")
        if images.is_floating_point():
            prepared = images.to(device=self.device, dtype=self.dtype)
        else:
            prepared = images.to(device=self.device, dtype=self.dtype) * self.preprocess_spec.rescale_factor
        target_size = scaled_sapiens2_size(self.preprocess_spec.size, input_scale)
        if tuple(prepared.shape[-2:]) != target_size:
            prepared = F.interpolate(
                prepared,
                size=target_size,
                mode=self.preprocess_spec.interpolation,
                align_corners=False,
            )
        mean = torch.tensor(self.preprocess_spec.mean, device=prepared.device, dtype=prepared.dtype).view(1, 3, 1, 1)
        std = torch.tensor(self.preprocess_spec.std, device=prepared.device, dtype=prepared.dtype).view(1, 3, 1, 1)
        return (prepared - mean) / std

    def features(
        self,
        images: torch.Tensor,
        *,
        preprocessed: bool = False,
        input_scale: float = 1.0,
    ) -> torch.Tensor:
        pixel_values = images if preprocessed else self.preprocess(images, input_scale=input_scale)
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
        model_info_loader: Callable | None = None,
        heartbeat_callback: Callable[[dict], None] | None = None,
        heartbeat_interval: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
        cache_clearer: Callable[[], None] | None = None,
        precision: str = "auto",
    ) -> None:
        self.cache_dir = Path(cache_dir).expanduser()
        uses_default_loaders = model_loader is None and processor_loader is None
        self.model_loader = model_loader or self._load_model
        self.processor_loader = processor_loader or self._load_processor
        self.model_info_loader = model_info_loader or self._load_model_info
        self._report_remote_inventory = model_info_loader is not None or uses_default_loaders
        self._verify_cached_assets = uses_default_loaders
        self.heartbeat_callback = heartbeat_callback
        self.heartbeat_interval = heartbeat_interval
        self.clock = clock
        self.cache_clearer = cache_clearer or self._clear_accelerator_cache
        self.precision = precision
        self._teacher: Sapiens2PretrainTeacher | None = None
        self.last_inventory: Sapiens2AssetInventory | None = None

    @staticmethod
    def _load_model(repo_id: str, **kwargs):
        from transformers import AutoModel

        return AutoModel.from_pretrained(repo_id, **kwargs)

    @staticmethod
    def _load_processor(repo_id: str, **kwargs):
        from transformers import AutoImageProcessor

        return AutoImageProcessor.from_pretrained(repo_id, **kwargs)

    @staticmethod
    def _load_model_info(**kwargs):
        from huggingface_hub import HfApi

        return HfApi().model_info(files_metadata=True, **kwargs)

    def _snapshot_path(self, spec: Sapiens2AssetSpec) -> Path:
        repo_folder = f"models--{spec.repo_id.replace('/', '--')}"
        return self.cache_dir / repo_folder / "snapshots" / spec.revision

    def _expected_bytes(self, spec: Sapiens2AssetSpec, *, local_files_only: bool) -> int | None:
        if local_files_only or not self._report_remote_inventory:
            return None
        try:
            info = self.model_info_loader(repo_id=spec.repo_id, revision=spec.revision)
        except Exception:
            return None
        siblings = tuple(getattr(info, "siblings", ()))
        names = {getattr(sibling, "rfilename", "") for sibling in siblings}
        canonical_single_file = "model.safetensors" in names

        def required(sibling) -> bool:
            name = getattr(sibling, "rfilename", "")
            if name in {"config.json", "preprocessor_config.json"}:
                return True
            if canonical_single_file:
                return name == "model.safetensors"
            return name.startswith("model") and name.endswith((".safetensors", ".bin", ".json"))

        sizes = [getattr(sibling, "size", None) for sibling in siblings if required(sibling)]
        known = [int(size) for size in sizes if isinstance(size, int) and size >= 0]
        return sum(known) if known else None

    def _inventory(self, spec: Sapiens2AssetSpec, *, local_files_only: bool) -> Sapiens2AssetInventory:
        snapshot = self._snapshot_path(spec)
        files = tuple(sorted(path for path in snapshot.rglob("*") if path.is_file())) if snapshot.is_dir() else ()
        names = tuple(path.relative_to(snapshot).as_posix() for path in files)
        actual_bytes = sum(path.stat().st_size for path in files)
        has_config = "config.json" in names
        has_processor = "preprocessor_config.json" in names
        has_weights = any(name.endswith((".safetensors", ".bin")) for name in names)
        return Sapiens2AssetInventory(
            expected_bytes=self._expected_bytes(spec, local_files_only=local_files_only),
            actual_bytes=actual_bytes,
            file_count=len(files),
            complete=has_config and has_processor and has_weights,
            cached_files=names,
        )

    def _record_inventory(self, spec: Sapiens2AssetSpec, *, local_files_only: bool) -> None:
        inventory = self._inventory(spec, local_files_only=local_files_only)
        self.last_inventory = inventory
        if self.heartbeat_callback is not None:
            self.heartbeat_callback(
                {
                    "operation": "sapiens2_asset_inventory",
                    "elapsed_seconds": 0.0,
                    "expected_bytes": inventory.expected_bytes,
                    "actual_bytes": inventory.actual_bytes,
                    "file_count": inventory.file_count,
                    "complete": inventory.complete,
                }
            )
        if self._verify_cached_assets and not inventory.complete:
            raise RuntimeError("the pinned Sapiens2 cache snapshot is missing config, processor, or model weights")

    @staticmethod
    def _clear_accelerator_cache() -> None:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @property
    def teacher(self) -> Sapiens2PretrainTeacher | None:
        return self._teacher

    def operation_heartbeat(
        self, operation: str, payload_factory: Callable[[], Mapping] | None = None
    ) -> ProgressHeartbeat:
        return ProgressHeartbeat(
            operation,
            self.heartbeat_callback,
            interval=self.heartbeat_interval,
            clock=self.clock,
            payload_factory=payload_factory,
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
                    **sapiens2_model_load_kwargs(self.precision, device),
                )
                model.eval().requires_grad_(False)
                place_sapiens2_model(model, device)
                self._record_inventory(requested, local_files_only=local_files_only)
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

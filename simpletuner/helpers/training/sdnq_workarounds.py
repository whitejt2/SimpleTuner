import logging
from functools import wraps

logger = logging.getLogger(__name__)

_PATCHED_FROM_FLOAT_ATTR = "_simpletuner_patched_from_float"
_TRITON_ALLOCATOR_ATTR = "_simpletuner_sdnq_allocator"
_ALLOCATOR_GUARD_ATTR = "_simpletuner_allocator_guard"


class _TritonScratchBuffer:
    def __init__(self, size: int, stream: int | None):
        import torch

        self.stream = stream
        self._ptr = torch.cuda.caching_allocator_alloc(size, stream=stream)

    def data_ptr(self) -> int:
        return self._ptr

    def __del__(self):
        ptr = getattr(self, "_ptr", 0)
        if ptr:
            try:
                import torch

                torch.cuda.caching_allocator_delete(ptr)
            except Exception:
                pass
            self._ptr = 0


def _detect_fake_mode(tensor) -> object | None:
    try:
        from torch._guards import detect_fake_mode

        return detect_fake_mode(tensor)
    except Exception:
        return None


def _configure_triton_allocator() -> None:
    try:
        import torch
        import triton
    except ImportError:
        return

    if not torch.cuda.is_available() or not hasattr(triton, "set_allocator"):
        return

    def allocate_scratch(size: int, alignment: int, stream: int | None):
        return _TritonScratchBuffer(size, stream)

    setattr(allocate_scratch, _TRITON_ALLOCATOR_ATTR, True)
    triton.set_allocator(allocate_scratch)


def _guard_sdnq_scaled_mm_dispatch() -> None:
    try:
        import sdnq.kernel_wrappers as kernel_wrappers
    except ImportError:
        return

    original_scaled_mm = getattr(kernel_wrappers, "sdnq_scaled_mm", None)
    if original_scaled_mm is None or getattr(original_scaled_mm, _ALLOCATOR_GUARD_ATTR, False):
        return

    @wraps(original_scaled_mm)
    def scaled_mm_with_allocator(*args, **kwargs):
        _configure_triton_allocator()
        return original_scaled_mm(*args, **kwargs)

    setattr(scaled_mm_with_allocator, _ALLOCATOR_GUARD_ATTR, True)
    kernel_wrappers.sdnq_scaled_mm = scaled_mm_with_allocator


def apply_sdnq_workarounds() -> None:
    try:
        from sdnq.training.tensor import SDNQTensor
    except ImportError:
        return

    _configure_triton_allocator()
    _guard_sdnq_scaled_mm_dispatch()

    if getattr(SDNQTensor, _PATCHED_FROM_FLOAT_ATTR, False):
        return

    original_from_float = SDNQTensor.from_float

    def from_float_dequantizing_existing_sdnq(weight, *args, **kwargs):
        if isinstance(weight, SDNQTensor) and _detect_fake_mode(weight) is None:
            weight = weight.dequantize()
        return original_from_float(weight, *args, **kwargs)

    SDNQTensor.from_float = staticmethod(from_float_dequantizing_existing_sdnq)
    setattr(SDNQTensor, _PATCHED_FROM_FLOAT_ATTR, True)
    logger.debug("Patched SDNQTensor.from_float to dequantize existing SDNQTensor inputs before requantizing.")

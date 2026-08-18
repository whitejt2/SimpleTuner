# Sapiens2 Dense Performance Design

## Issue boundary

This design implements the performance and memory follow-up for issue #7. It does not alter the dense target definitions, loss functions, task cadence, or loss weights.

## Problem

Rotating Sapiens2 dense teachers repeatedly deserialize and quantize large checkpoints. Backpropagation through a frozen teacher can also retain enough CUDA saved tensors to exceed a 16 GiB training budget, while unconditional CPU offload can make every dense step unnecessarily slow.

## Design

- Add an optional CPU-resident teacher cache and startup prefetch. Only the active teacher moves to the accelerator; cached teachers remain quantized in system memory.
- Add a bounded saved-tensor GPU budget. Saved autograd tensors remain byte-identical, but tensors beyond the budget are moved to CPU until backward needs them.
- Keep teacher compilation opt-in because compile warm-up and graph compatibility are workload-dependent.
- Add TorchAO FP8 as an experimental teacher precision alongside BF16 and NF4.
- Preserve deterministic task rotation when resuming configurations whose enabled task variants changed.
- Emit separate forward, backward, unload, saved-GPU, and saved-CPU metrics so optimization decisions are evidence-based.

## Safety

Defaults preserve the bounded-memory behavior: no CPU teacher cache, no compilation, and a zero MiB saved-tensor GPU budget. Dense targets and gradients are not approximated or skipped.

## Verification

Unit tests cover configuration validation, cache/prefetch lifecycle, saved-tensor placement, task-rotation migration, precision dispatch, CLI serialization, and gradient preservation through the TAE fallback.

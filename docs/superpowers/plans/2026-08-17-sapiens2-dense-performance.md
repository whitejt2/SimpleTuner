# Sapiens2 Dense Performance Implementation Plan

**Goal:** Reduce repeated Sapiens2 teacher setup and control dense-step memory without weakening the dense training signal.

## Tasks

- [x] Add tested teacher cache, prefetch, compile, and saved-tensor budget configuration.
- [x] Add CPU teacher reuse with explicit accelerator movement and cleanup.
- [x] Add bounded saved-tensor offload while preserving autograd.
- [x] Add experimental TorchAO FP8 teacher loading.
- [x] Preserve task rotation across compatible enabled-task changes on resume.
- [x] Add timing and memory attribution metrics.
- [x] Verify differentiable TAE decode fallback and dense-gradient flow.
- [x] Run the complete focused regression suite before committing the bounded changes.

Tracking: issue #7.

# Staged Sapiens2 Auxiliary Gradient Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Preserve exact first-order Sapiens2 identity and dense signals while freeing decoder/teacher graphs before the 1024 Krea backward.

**Architecture:** Split reverse-mode differentiation at `model_prediction`. A custom scalar proxy carries the precomputed boundary gradient into the existing combined loss without changing the reported forward value.

**Tech Stack:** Python 3.13, PyTorch autograd, unittest/pytest, SimpleTuner Sapiens2 coordinator.

---

### Task 1: Specify exact staged-gradient behavior

**Files:**
- Test: `tests/test_identity_anchor.py`

- [ ] **Step 1: Write the failing gradient-equivalence test**

Import `stage_loss_gradient_at_tensor`. Build identical direct and staged scalar graphs from a trainable tensor, assert equal scalar values, then compare gradients from `torch.autograd.grad`.

- [ ] **Step 2: Run the focused test and verify RED**

Run: `python -m pytest -q tests/test_identity_anchor.py -k staged_gradient`

Expected: collection fails because `stage_loss_gradient_at_tensor` does not exist.

### Task 2: Implement the boundary-gradient proxy

**Files:**
- Modify: `simpletuner/helpers/training/identity_anchor.py`
- Modify: `simpletuner/helpers/training/dense_anchors.py`
- Test: `tests/test_identity_anchor.py`

- [ ] **Step 1: Add the minimal custom autograd function and public helper**

The helper validates a scalar loss and differentiable boundary, computes `torch.autograd.grad(loss, boundary)`, and passes the detached gradient plus detached loss value to a custom `torch.autograd.Function`. Its backward returns `boundary_gradient * upstream_gradient` only for the boundary input.

- [ ] **Step 2: Stage the identity loss before returning it**

In `IdentityAnchorRegularizer.compute_loss` and `DenseAnchorRegularizer.compute_loss`, preserve the raw metric value, register teacher cleanup, then replace the returned weighted scalar with `stage_loss_gradient_at_tensor(auxiliary_loss, model_output["model_prediction"])`.

- [ ] **Step 3: Run focused and regression tests**

Run: `python -m pytest -q tests/test_identity_anchor.py tests/test_dense_anchors.py tests/test_sapiens2.py tests/test_wandb_diagnostics.py tests/test_config_field_validation.py`

Expected: all tests pass, with the existing optional skip only.

- [ ] **Step 4: Commit the bounded implementation**

```bash
git add simpletuner/helpers/training/identity_anchor.py simpletuner/helpers/training/dense_anchors.py tests/test_identity_anchor.py tests/test_dense_anchors.py
git commit -m "perf: stage Sapiens2 gradients before model backward"
```

### Task 3: Prove runtime stability and finish the benchmark

**Files:**
- Create: `docs/benchmarks/2026-08-18-krea2-1024-cold-epoch.md`

- [ ] **Step 1: Warm diagnostic**

Restart the server with `WANDB_MODE=offline`, reuse caches, and require progress beyond identity step 24 and the deferred Pointmap event.

- [ ] **Step 2: Cold cleanup**

Stop training, remove only the benchmark output, Sapiens identity/dense target caches, and dataset aspect metadata. Preserve Krea Raw, Turbo LoRA, all four Sapiens2 1B checkpoints, dataset files, source, and virtual environment.

- [ ] **Step 3: Run one complete epoch**

Start the active benchmark config and monitor all 138 steps, the step-100 checkpoint, Turbo validation, offline W&B directory, and final ComfyUI weight.

- [ ] **Step 4: Record and commit evidence**

Document wall-clock and phase timings, event timings, artifact paths/sizes, validation results, exact config invariants, and verification commands. Commit the benchmark report, merge with `--no-ff`, and push the tracked branches.

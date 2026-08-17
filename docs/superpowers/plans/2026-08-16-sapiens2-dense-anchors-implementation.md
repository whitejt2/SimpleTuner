# Sapiens2 Dense Anchors Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Preserve the historically successful decoded-x0 dense-anchor method using all five official Sapiens2 1B task models, rotating one dense task every eight optimizer steps.

**Architecture:** Dense tasks share the Sapiens2 lifecycle and auxiliary cache introduced by identity anchoring. A deterministic queue rotates pose, segmentation, normal, pointmap, and matting. Only one teacher is resident at a time. Target maps are precomputed atomically; prediction loss backpropagates through Sapiens and decode to the trainable adapter while teacher parameters remain frozen.

**Tech Stack:** PyTorch, Sapiens2 1B task heads, SimpleTuner VAE/TAE decode, `unittest`, RTX 5080 hardware verification.

---

### Task 1: Define dense tasks and exact official assets

**Files:**
- Modify: `simpletuner/helpers/training/sapiens2.py`
- Create: `simpletuner/helpers/training/dense_anchors.py`
- Create: `tests/test_dense_anchors.py`

- [ ] Write failing tests mapping tasks exactly to `facebook/sapiens2-pose-1b`, `facebook/sapiens2-seg-1b`, `facebook/sapiens2-normal-1b`, `facebook/sapiens2-pointmap-1b`, and `facebook/sapiens2-matting-1b`.
- [ ] Test task-specific output contracts, masks/valid regions, interpolation modes, normalization, and loss adapters without downloading weights.
- [ ] Reject task/model mismatches and non-1B defaults rather than substituting models.
- [ ] Implement `DenseTask` and a task-adapter registry whose outputs have explicit units/shapes.
- [ ] Run `.venv/bin/python -m unittest -v tests.test_dense_anchors`.

Proposed commit: `feat: define Sapiens2 1B dense task adapters`

### Task 2: Implement the collision-safe rotating queue

**Files:**
- Modify: `simpletuner/helpers/training/auxiliary_schedule.py`
- Modify: `tests/test_auxiliary_schedule.py`

- [ ] Add failing sequence tests covering at least 120 optimizer steps. Dense is due every 8 steps and rotates in fixed order; each task therefore runs every 40 steps.
- [ ] Assert that when identity and dense collide, identity runs first, dense is deferred to the next optimizer step, and no event is dropped or duplicated.
- [ ] Test checkpoint/resume immediately before and after collisions, gradient accumulation, skipped optimizer steps, and distributed rank agreement.
- [ ] Implement a serializable pending-event queue with stable `(due_step, priority, sequence)` ordering.
- [ ] Rerun `tests.test_auxiliary_schedule`.

Proposed commit: `feat: schedule collision-safe dense anchors`

### Task 3: Precompute all dense targets atomically

**Files:**
- Modify: `simpletuner/helpers/training/auxiliary_cache.py`
- Modify: `simpletuner/helpers/training/dense_anchors.py`
- Modify: `tests/test_dense_anchors.py`

- [ ] Write failing tests for task-specific cache identities, dataset/preprocess fingerprints, model revisions, masks, dtype/shape metadata, corrupt/incomplete cache recovery, and distributed production.
- [ ] Test strict preflight: training cannot begin until every enabled task has complete targets for every selected sample.
- [ ] Implement sequential teacher lifecycle so only one task model is resident during precompute; release and verify memory before loading the next.
- [ ] Emit heartbeat/progress/rate/ETA and current task every 30 seconds.
- [ ] Rerun dense-anchor tests.

Proposed commit: `feat: precompute dense targets with bounded memory`

### Task 4: Implement decoded-x0 dense losses and gradients

**Files:**
- Modify: `simpletuner/helpers/training/dense_anchors.py`
- Modify: `simpletuner/helpers/models/common.py`
- Modify: `tests/test_dense_anchors.py`

- [ ] Write failing per-task autograd tests that estimate x0, decode with VAE/TAE, forward the frozen task head with gradients only to its input, apply valid masks, and produce finite loss/LoRA gradients.
- [ ] Test teacher parameters remain unchanged, the correct task is active, teacher unload occurs, and missing/nonfinite results fail loudly.
- [ ] Implement task losses behind the existing generic auxiliary hook. Preserve the historical method; do not replace it with a feature-only surrogate.
- [ ] Record per-task loss, decode/teacher/load/unload timings, cache hit rate, and peak allocated/reserved VRAM.
- [ ] Rerun dense, identity, auxiliary scheduler, and model-foundation tests.

Proposed commit: `feat: train with decoded-x0 Sapiens2 dense anchors`

### Task 5: Expose configuration and maintained Krea defaults

**Files:**
- Modify: `simpletuner/simpletuner_sdk/server/services/field_registry/sections/loss.py`
- Modify: `simpletuner/helpers/models/krea2/model.py`
- Verify: `simpletuner/helpers/configuration/cmd_args.py`
- Modify: `simpletuner/simpletuner_sdk/server/services/experimental_registry.py`
- Modify: `config/examples/krea2/krea2-peft-cradio-sapiens-v1.json`
- Modify: `tests/test_config_field_validation.py`
- Modify: `tests/test_krea_experimental_preset.py`

- [ ] Add tests for global default-off, five enabled Krea tasks, dense interval 8, rotation order, per-task weights, revision/cache/preflight fields, and identity priority.
- [ ] Render a compact task table in Projects with asset/download/cache/readiness state; canonical editing remains in the loss field section.
- [ ] Keep advanced model overrides possible but set every canonical Sapiens model to 1B.
- [ ] Rerun config, preset, and Projects tests.

Proposed commit: `feat(ui): configure five Sapiens2 dense anchors`

### Task 6: Documentation and hardware acceptance

**Files:**
- Modify: `documentation/OPTIONS.md` and translated variants
- Create: `documentation/experimental/SAPIENS2_ANCHORS.md`
- Create: translations for `zh`, `ja`, `pt-BR`, `es`, and `hi`

- [ ] Document task cadence, collision behavior, model/cache storage, target precompute, teacher residency, metrics, and recovery from interruption.
- [ ] Run disabled-feature throughput comparison; require within 5% of baseline.
- [ ] Run at least 50 Krea/NF4 optimizer steps on RTX 5080 16 GB. Verify identity and each of pose/seg/normal/pointmap/matting executes at least once.
- [ ] Assert no OOM, nonfinite loss, absent LoRA gradients, teacher parameter gradients, silent fallback, or WSL crash.
- [ ] Record step timing with and without each auxiliary event so overhead is attributable.
- [ ] Run focused suites and `.venv/bin/python -m unittest -v -f`.

Proposed commit: `docs: document Sapiens2 identity and dense anchoring`

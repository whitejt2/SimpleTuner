# W&B Diagnostics and Artifacts Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Provide coherent W&B metrics, validation media, redacted configuration, logs, and optional checkpoint artifacts without blocking the training hot path or deleting local checkpoints unsafely.

**Architecture:** A tracker-neutral diagnostics snapshot is assembled by training components and emitted through a W&B-specific sink. Artifact upload runs on a bounded background queue owned by rank zero. Checkpoint deletion is an advanced opt-in transaction allowed only after W&B confirms the complete artifact and local retention rules pass.

**Tech Stack:** Accelerate trackers, Weights & Biases SDK, Python worker queue, SimpleTuner checkpoint/validation services, `unittest`.

---

### Task 1: Define tracker-neutral diagnostics

**Files:**
- Create: `simpletuner/helpers/training/diagnostics.py`
- Create: `tests/test_training_diagnostics.py`

- [ ] Write failing tests for stable metric names/types and snapshots covering optimizer/LR/loss, throughput, dataloader/cache, GPU memory, quantization/compile, validation, CREPA, identity, dense tasks, and auxiliary timings.
- [ ] Test rank reduction, missing optional sources, nonfinite filtering with warnings, and bounded cardinality.
- [ ] Implement immutable snapshot/namespace helpers; components contribute mappings and do not import W&B.
- [ ] Run `.venv/bin/python -m unittest -v tests.test_training_diagnostics`.

Proposed commit: `feat: aggregate tracker-neutral training diagnostics`

### Task 2: Add a W&B diagnostics sink

**Files:**
- Create: `simpletuner/helpers/training/wandb_diagnostics.py`
- Modify: `simpletuner/helpers/training/trainer.py`
- Modify: `simpletuner/helpers/training/validation_images.py`
- Create: `tests/test_wandb_diagnostics.py`

- [ ] Write failing SDK-mocked tests for one rank-zero log call per optimizer step, explicit global step, grouped namespaces, validation image captions/tables, resume identity, offline mode, and graceful W&B-disabled behavior.
- [ ] Refactor the fragmented `wandb_logs` assembly around the trainer's optimizer/logging section into diagnostics collection plus sink emission.
- [ ] Route validation media through the sink while preserving non-W&B trackers.
- [ ] Ensure enabled W&B failures are visible and policy-controlled; never silently discard all tracking.
- [ ] Run `.venv/bin/python -m unittest -v tests.test_training_diagnostics tests.test_wandb_diagnostics`.

Proposed commit: `feat: synchronize rich W&B diagnostics and media`

### Task 3: Redact and upload configuration/log artifacts

**Files:**
- Create: `simpletuner/helpers/training/artifact_redaction.py`
- Create: `tests/test_artifact_redaction.py`
- Modify: `simpletuner/helpers/training/wandb_diagnostics.py`

- [ ] Write failing tests that remove tokens, authorization headers, environment secrets, local dataset/output/cache paths, username/home paths, and URL credentials while retaining useful hyperparameters.
- [ ] Test recursive dictionaries/lists, config text, log lines, object reprs, and a deny-by-default unknown-secret pattern.
- [ ] Implement redacted config and selected-log artifact creation in a temporary staging directory with cleanup.
- [ ] Upload only when explicitly enabled; keep this independent from checkpoint deletion.
- [ ] Run focused redaction and W&B tests.

Proposed commit: `feat: upload redacted W&B run artifacts`

### Task 4: Implement bounded asynchronous checkpoint upload

**Files:**
- Create: `simpletuner/helpers/training/wandb_artifacts.py`
- Modify: `simpletuner/helpers/training/trainer.py`
- Create: `tests/test_wandb_artifacts.py`

- [ ] Write failing tests for rank-zero queue ownership, bounded queue/backpressure, immutable checkpoint snapshot, checksum/manifest, retries, shutdown drain, resume, failed upload retention, and process interruption.
- [ ] Hook upload after `_run_standard_checkpoint` completes successfully; never upload a partially written checkpoint.
- [ ] Implement `ArtifactUploadManager` with explicit `submit`, `poll`, and `close` lifecycle and surfaced background exceptions.
- [ ] Keep training overhead measurable and avoid copying checkpoints when the filesystem can safely reference a completed immutable directory.
- [ ] Run `.venv/bin/python -m unittest -v tests.test_wandb_artifacts tests.test_wandb_diagnostics`.

Proposed commit: `feat: upload checkpoints asynchronously to W&B`

### Task 5: Add opt-in verified local deletion

**Files:**
- Modify: `simpletuner/helpers/training/wandb_artifacts.py`
- Modify: `tests/test_wandb_artifacts.py`
- Modify: checkpoint cleanup/retention integration

- [ ] Add failing tests requiring explicit deletion opt-in, W&B artifact committed state, matching manifest/checksums, minimum local retention, no active resume checkpoint, and no outstanding readers.
- [ ] Test all failure paths retain local data and provide actionable status.
- [ ] Implement deletion as a post-verification retention action using existing checkpoint cleanup primitives. Default is off.
- [ ] Run artifact and checkpoint cleanup tests.

Proposed commit: `feat: optionally retire verified W&B checkpoints`

### Task 6: Fields, Projects, docs, and performance gate

**Files:**
- Modify: `simpletuner/simpletuner_sdk/server/services/field_registry/sections/logging_fields.py`
- Verify: `simpletuner/helpers/configuration/cmd_args.py`
- Modify: `simpletuner/simpletuner_sdk/server/services/experimental_registry.py`
- Modify: `documentation/OPTIONS.md` and translated variants
- Modify: relevant config/UI tests

- [ ] Add global default-off artifact fields for config, logs, checkpoints, queue size/retries, deletion, and retention. Rich scalar diagnostics may follow existing `report_to=wandb` semantics.
- [ ] Show queue/upload/error/verified state in Projects without adding another settings store.
- [ ] Document security/redaction, offline behavior, queue shutdown, resume, retention, and deletion safeguards.
- [ ] Benchmark with artifacts disabled and scalar logging enabled; attribute overhead and require disabled behavior within 5% of baseline.
- [ ] Run focused tests and full suite.

Proposed commit: `docs: document W&B diagnostics and artifact safety`

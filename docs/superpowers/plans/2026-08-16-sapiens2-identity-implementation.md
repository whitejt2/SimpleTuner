# Sapiens2 Identity Anchor Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a generic identity-preservation auxiliary loss using the frozen `facebook/sapiens2-pretrain-1b` teacher, enabled by the maintained Krea preset every 10 optimizer steps.

**Architecture:** A shared auxiliary scheduler decides when regularizers run. A Sapiens2 asset/lifecycle layer owns one BF16 frozen teacher, preprocessing, cache identity, load/unload, and metrics. The identity regularizer estimates x0, decodes it, extracts teacher features with gradients only through the decoded prediction, and compares them to atomically cached target features.

**Tech Stack:** PyTorch, Hugging Face Hub/Transformers, SimpleTuner model foundation, VAE/TAE decode, `unittest`.

---

### Task 1: Build deterministic auxiliary scheduling primitives

**Files:**
- Create: `simpletuner/helpers/training/auxiliary_schedule.py`
- Create: `tests/test_auxiliary_schedule.py`

- [ ] Write failing tests for `PeriodicAuxiliary(name, every_n_steps, priority)`, optimizer-step rather than microstep semantics, resume from global step, disabled tasks, and stable priority ordering.
- [ ] Run `.venv/bin/python -m unittest -v tests.test_auxiliary_schedule`; expect import failure.
- [ ] Implement pure scheduling state with serializable `state_dict`/`load_state_dict`; no model loading or loss computation belongs here.
- [ ] Define identity as interval 10 and higher priority than dense work.
- [ ] Rerun the focused test.

Proposed commit: `feat: add deterministic auxiliary scheduler`

### Task 2: Implement Sapiens2 asset and teacher lifecycle

**Files:**
- Create: `simpletuner/helpers/training/sapiens2.py`
- Create: `tests/test_sapiens2.py`

- [ ] Write failing mocked tests for exact repository `facebook/sapiens2-pretrain-1b`, pinned revision support, cache directory identity, BF16/eval/frozen parameters, preprocessing metadata, one live teacher, device offload/unload, and actionable load errors.
- [ ] Test that enabled models never silently substitute a different size/task/revision.
- [ ] Add heartbeat injection and assert an event at least every 30 seconds during simulated download/load/precompute.
- [ ] Implement `Sapiens2AssetSpec`, `Sapiens2TeacherManager`, and `Sapiens2PretrainTeacher` with dependency injection for offline unit tests.
- [ ] Add an opt-in network smoke test controlled by `SIMPLETUNER_RUN_MODEL_DOWNLOAD_TESTS=1`.
- [ ] Run `.venv/bin/python -m unittest -v tests.test_sapiens2`.

Proposed commit: `feat: manage Sapiens2 1B teacher assets`

### Task 3: Cache target identity features atomically

**Files:**
- Create: `simpletuner/helpers/training/identity_anchor.py`
- Create: `simpletuner/helpers/training/auxiliary_cache.py`
- Create: `tests/test_identity_anchor.py`

- [ ] Write failing tests for cache keys containing source fingerprint, crop/resize transform, teacher repo/revision, feature layer, and cache schema version.
- [ ] Test temp-file plus atomic rename, interrupted-write cleanup, corruption detection, distributed rank-zero production/barrier, and no target tensor requiring gradients.
- [ ] Implement cache reader/writer and `IdentityAnchor.prepare_targets(...)`; never reuse stale targets across preprocessing/model revisions.
- [ ] Emit progress/count/rate/ETA heartbeat records every 30 seconds.
- [ ] Run `.venv/bin/python -m unittest -v tests.test_identity_anchor`.

Proposed commit: `feat: cache Sapiens2 identity targets atomically`

### Task 4: Integrate identity loss into the generic training path

**Files:**
- Modify: `simpletuner/helpers/training/identity_anchor.py`
- Modify: `simpletuner/helpers/models/common.py`
- Modify: `simpletuner/helpers/training/save_hooks.py`
- Modify: `simpletuner/helpers/training/trainer.py`
- Modify: `tests/test_identity_anchor.py`
- Modify: relevant model-foundation tests

- [ ] Add failing autograd tests: estimate x0 using model/scheduler APIs, decode predicted x0, run the frozen teacher with input gradients enabled, produce a finite weighted loss, update LoRA parameters, and never update teacher/VAE parameters.
- [ ] Test identity runs at global optimizer steps 10/20/30, survives gradient accumulation and resume, and raises on missing cached targets.
- [ ] Implement one auxiliary-loss hook in the model foundation; do not splice model-specific branches into the trainer loop.
- [ ] Save/restore auxiliary scheduler state in checkpoints.
- [ ] Record loss, teacher time, decode time, cache hit rate, and peak allocated/reserved VRAM through a neutral metrics mapping.
- [ ] Run focused identity and model-foundation tests.

Proposed commit: `feat: add periodic Sapiens2 identity anchor`

### Task 5: Add fields, Projects readiness, preset values, and docs

**Files:**
- Modify: `simpletuner/simpletuner_sdk/server/services/field_registry/sections/loss.py`
- Modify: `simpletuner/helpers/models/krea2/model.py`
- Verify: `simpletuner/helpers/configuration/cmd_args.py`
- Modify: `simpletuner/simpletuner_sdk/server/services/experimental_registry.py`
- Modify: `config/examples/krea2/krea2-peft-cradio-sapiens-v1.json`
- Modify: `tests/test_config_field_validation.py`
- Modify: `tests/test_krea_experimental_preset.py`
- Modify: `documentation/OPTIONS.md` and translated variants

- [ ] Add tests for global disabled defaults, exact 1B repo, interval 10, weight/ramp/cache/revision fields, positive ranges, and Projects asset/readiness reporting.
- [ ] Expose an advanced override but make the maintained preset canonical for Sapiens2 pretrain 1B.
- [ ] Update the preset merge allowlist without touching private operational values.
- [ ] Document download/cache footprint, preprocessing, cadence, metrics, and failure behavior in all required languages.
- [ ] Run focused tests, disabled-overhead benchmark, and include identity in the 50-step hardware gate.

Proposed commit: `docs: expose Sapiens2 identity anchoring`

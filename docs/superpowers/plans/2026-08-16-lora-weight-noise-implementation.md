# LoRA Weight Noise Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add deterministic, configurable noise to trainable adapter weights after successful optimizer steps, with no effect on frozen base-model parameters and with the maintained Krea preset leaving it disabled.

**Architecture:** A pure selector identifies adapter parameters by trainability plus adapter metadata/type, then a rank-consistent noise controller applies relative or absolute noise after a real optimizer update. Schedules are functions of optimizer global step and serialize with checkpoints. The trainer calls one narrow post-step hook.

**Tech Stack:** PyTorch distributed RNG, PEFT/LoRA parameter metadata, SimpleTuner trainer/config UI, `unittest`.

---

### Task 1: Define adapter selection and noise math

**Files:**
- Create: `simpletuner/helpers/training/weight_noise.py`
- Create: `tests/test_weight_noise.py`

- [ ] Write failing tests for LoRA-only selection, include/exclude patterns, no frozen/base/bias/optimizer-state mutation, relative and absolute modes, sigma zero no-op, and dtype/device preservation.
- [ ] Test relative scale for zero and near-zero tensors with an explicit epsilon rule.
- [ ] Implement `AdapterParameterSelector`, `WeightNoiseConfig`, and pure noise application over injected generators.
- [ ] Use adapter metadata/types where available; names are a validated fallback, not the only criterion.
- [ ] Run `.venv/bin/python -m unittest -v tests.test_weight_noise`.

Proposed commit: `feat: implement adapter-only weight noise`

### Task 2: Add schedules and distributed determinism

**Files:**
- Modify: `simpletuner/helpers/training/weight_noise.py`
- Modify: `tests/test_weight_noise.py`

- [ ] Add failing tests for constant, linear warmup/decay, cosine, and bounded schedules; step zero, terminal step, and resume must match exactly.
- [ ] Test identical rank results from a shared base seed plus optimizer step/parameter stable key, without depending on Python hash randomization.
- [ ] Test skipped optimizer steps, gradient accumulation microsteps, overflow/no-update steps, and checkpoint state restoration do not consume/apply noise.
- [ ] Implement stable digest-derived per-parameter seeds and serializable controller state.
- [ ] Rerun the focused test.

Proposed commit: `feat: schedule deterministic distributed weight noise`

### Task 3: Integrate one post-optimizer-step hook

**Files:**
- Modify: `simpletuner/helpers/training/trainer.py`
- Modify: `simpletuner/helpers/training/save_hooks.py`
- Modify: `tests/test_weight_noise.py`
- Modify: trainer optimizer-step tests

- [ ] Add failing integration tests around the existing `optimizer.step()` site proving noise runs only after a successful synchronized optimizer update and before the next forward.
- [ ] Test multiple optimizers/adapters, gradient scaler overflow, accumulation, resume, and disabled zero-overhead behavior.
- [ ] Instantiate the controller once and call `after_optimizer_step(global_step, named_parameters)` through a narrow hook.
- [ ] Log effective sigma, schedule multiplier, affected tensor/parameter counts, and update norm through tracker-neutral diagnostics.
- [ ] Run focused weight-noise and trainer tests.

Proposed commit: `feat: apply LoRA weight noise after optimizer updates`

### Task 4: Configuration, Projects, preset, and docs

**Files:**
- Modify: `simpletuner/simpletuner_sdk/server/services/field_registry/sections/lora.py`
- Verify: `simpletuner/helpers/configuration/cmd_args.py`
- Modify: `simpletuner/simpletuner_sdk/server/services/experimental_registry.py`
- Modify: `config/examples/krea2/krea2-peft-cradio-sapiens-v1.json`
- Modify: `tests/test_config_field_validation.py`
- Modify: `tests/test_krea_experimental_preset.py`
- Modify: `documentation/OPTIONS.md` and translated variants

- [ ] Add tests for enable, mode, sigma, schedule, warmup/end, seed, include/exclude patterns, and validation errors.
- [ ] Keep global and Krea preset defaults disabled. When a user enables relative mode in the Krea preset, the documented starting sigma is `0.0125`.
- [ ] Make Projects show configured/disabled/readiness state and link to canonical LoRA fields.
- [ ] Document quality/risk tradeoffs, post-step semantics, determinism, resume, and metrics.
- [ ] Run focused tests, disabled-throughput comparison within 5%, a short enabled determinism run, and the full suite.

Proposed commit: `docs: expose deterministic LoRA weight noise`

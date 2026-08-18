# Sapiens2 Teacher Input Scale Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add independent training-time Sapiens2 teacher input scales and run the KREA2 1024 cold-epoch benchmark at half-scale teacher resolution.

**Architecture:** Teacher wrappers accept an optional scale for differentiable predictions while target generation keeps the official preprocessing size. Identity and dense regularizer configs validate and forward separate scale values. UI fields expose the controls, and the benchmark selects `0.5` for both.

**Tech Stack:** Python, PyTorch, unittest/pytest, SimpleTuner field registry and JSON configs.

---

### Task 1: Scaled teacher preprocessing

**Files:**
- Modify: `tests/test_sapiens2.py`
- Modify: `tests/test_dense_anchors.py`
- Modify: `simpletuner/helpers/training/sapiens2.py`
- Modify: `simpletuner/helpers/training/dense_anchors.py`

- [ ] Write failing tests proving `input_scale=0.5` produces 512-by-384 teacher inputs, preserves gradients, and does not affect default target preprocessing.
- [ ] Run the focused tests and confirm failure because the scale arguments do not exist.
- [ ] Add a shared bounded scale validator and optional scale parameters to identity `features()` and dense `prediction()` preprocessing paths; leave target calls at `1.0`.
- [ ] Run the focused tests and confirm they pass.
- [ ] Commit the teacher preprocessing change.

### Task 2: Configuration and regularizer propagation

**Files:**
- Modify: `tests/test_identity_anchor.py`
- Modify: `tests/test_dense_anchors.py`
- Modify: `simpletuner/helpers/training/identity_anchor.py`
- Modify: `simpletuner/helpers/training/dense_anchors.py`

- [ ] Write failing tests for defaults, valid half-scale parsing, invalid bounds, and propagation into differentiable teacher calls.
- [ ] Run the focused tests and confirm the missing fields/arguments cause the expected failures.
- [ ] Add `teacher_input_scale` to both config dataclasses and regularizers, validate `0.25 <= scale <= 1.0`, and forward it only during runtime anchor loss.
- [ ] Run identity and dense-anchor tests and confirm they pass.
- [ ] Commit the regularizer configuration change.

### Task 3: UI, experimental registry, docs, and benchmark values

**Files:**
- Modify: `tests/test_config_field_validation.py`
- Modify: `tests/test_krea_experimental_preset.py`
- Modify: `simpletuner/simpletuner_sdk/server/services/field_registry/sections/loss.py`
- Modify: `simpletuner/simpletuner_sdk/server/services/experimental_registry.py`
- Modify: `config/examples/krea2/krea2-1024-cold-epoch-benchmark.json`
- Modify: `/home/simpletuner/.simpletuner/config/KREA2-1024-Cold-Epoch-Benchmark/config.json`

- [ ] Write failing field-registry tests for the two bounded numeric controls.
- [ ] Run the tests and confirm the fields are absent.
- [ ] Register and document both advanced fields, add them to the Sapiens2 experimental registry, and set both benchmark values to `0.5`.
- [ ] Run field/config tests and verify live/source benchmark parity.
- [ ] Commit the UI and benchmark configuration change.

### Task 4: Integration and measured epoch

**Files:**
- Modify: `docs/superpowers/plans/2026-08-17-krea2-cold-epoch-benchmark.md`
- Create: `docs/benchmarks/2026-08-18-krea2-1024-cold-epoch.md`

- [ ] Run all focused Sapiens2, config, and KREA preset tests.
- [ ] Merge the bounded feature commits into `main`, restart the server, and verify both scale values reach the worker command.
- [ ] Remove the aborted benchmark output and regenerated run caches while preserving all four Sapiens2 1B checkpoints, KREA Raw, and the exact Turbo LoRA.
- [ ] Launch one clean 1024 epoch and monitor through step 100 checkpoint/Turbo validation and terminal completion.
- [ ] Record start/end timestamps, phase timings, ordinary/anchor step timings, final loss, artifacts, and retained cache inventory.
- [ ] Run final verification, commit the benchmark record, merge, and push `main`.

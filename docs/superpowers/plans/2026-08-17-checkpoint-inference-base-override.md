# Checkpoint Inference Base Override Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Let Checkpoint Inference load a compatible inference base and flavour without changing the training environment.

**Architecture:** Carry two optional values through the existing modal `settings` payload. Normalize them in the worker and merge them into the worker-private trainer config before `Trainer` is constructed.

**Tech Stack:** Python 3.13, FastAPI service layer, Alpine.js WebUI, unittest, Jest.

---

### Task 1: Worker configuration override

**Files:**
- Modify: `simpletuner/inference.py`
- Test: `tests/test_checkpoint_inference_worker.py`

- [ ] Add a failing test that constructs `CheckpointInferenceRuntime` with inference settings and asserts `Trainer` receives overridden `--pretrained_model_name_or_path` and `--model_flavour` values.
- [ ] Run `.venv/bin/python -m unittest -v tests.test_checkpoint_inference_worker` and verify the new assertion fails because settings are not accepted.
- [ ] Add an optional `settings` argument to the runtime and apply trimmed, non-empty override values before constructing `Trainer`.
- [ ] Pass session settings into each runtime from `run_checkpoint_inference`.
- [ ] Rerun the worker tests and verify they pass.

### Task 2: Service payload and validation

**Files:**
- Modify: `simpletuner/simpletuner_sdk/server/routes/checkpoints.py`
- Modify: `simpletuner/simpletuner_sdk/server/services/checkpoint_inference_service.py`
- Test: `tests/test_checkpoint_inference_routes.py`
- Test: `tests/test_checkpoint_inference_service.py`

- [ ] Add failing tests proving valid overrides reach the submitted job and non-string override values are rejected.
- [ ] Run `.venv/bin/python -m unittest -v tests.test_checkpoint_inference_service` and verify the new rejection/normalization expectations fail.
- [ ] Add both optional bounded-string fields to `InferenceSettings`, then normalize whitespace-only values before job submission.
- [ ] Rerun the service tests and verify they pass.

### Task 3: Checkpoint Inference UI

**Files:**
- Modify: `simpletuner/simpletuner_sdk/server/routes/webui_state.py`
- Modify: `simpletuner/templates/checkpoints_tab.html`
- Modify: `simpletuner/static/js/modules/checkpoints.js`
- Test: `tests/test_webui_api.py`
- Test: `tests/js/checkpoints_inference.test.js`

- [ ] Add failing Jest expectations that saved settings restore both override fields and inference requests serialize non-empty values.
- [ ] Run `npm test -- --runInBand tests/js/checkpoints_inference.test.js` and verify the expectations fail.
- [ ] Add both fields to `CheckpointInferenceSettingsPayload`, add two optional setup controls, and wire them into persisted form state and `inferenceSettings()`.
- [ ] Rerun the focused Jest suite and verify it passes.
- [ ] Run the checkpoint-inference Selenium scenario because the change crosses Alpine template/store wiring.

### Task 4: Verification and integration

**Files:**
- Verify all files above.

- [ ] Run both focused Python suites and the focused Jest suite.
- [ ] Inspect the diff for accidental training-config mutation, fallback behavior, secrets, or local paths.
- [ ] Merge the verified feature branch into `main` without publishing it.
- [ ] Restart the SimpleTuner server so it serves the updated UI and worker code.
- [ ] Run checkpoint 176 against `krea/Krea-2-Turbo` at 1024x1024, 8 steps, guidance 0, seed 42 and inspect the artifact.
- [ ] Update the training environment to fresh Raw validation at 1024x1024, 52 steps, guidance 3.5; archive the stale base benchmark; resume checkpoint 176 and verify the next training step.

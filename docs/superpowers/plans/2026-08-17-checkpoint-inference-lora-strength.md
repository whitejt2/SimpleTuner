# Checkpoint Inference LoRA Strength Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a `-5.0` to `5.0` trained-LoRA strength control to checkpoint inference without changing checkpoint files or Turbo/assistant adapter strength.

**Architecture:** Extend the existing inference `settings` object with `lora_strength`. Validate it at the FastAPI boundary and service boundary, render it as synchronized range/number inputs, and forward it to the existing `Validation.validate_prompt(adapter_strength=...)` mechanism for every initial or keep-loaded generation.

**Tech Stack:** FastAPI/Pydantic, Python checkpoint worker, Alpine.js, Bootstrap, Jest, pytest/unittest.

---

### Task 1: API and service contract

**Files:**
- Modify: `simpletuner/simpletuner_sdk/server/routes/checkpoints.py`
- Modify: `simpletuner/simpletuner_sdk/server/services/checkpoint_inference_service.py`
- Test: `tests/test_checkpoint_inference_routes.py`
- Test: `tests/test_checkpoint_inference_service.py`

- [ ] **Step 1: Write failing route tests**

Add assertions that `settings.lora_strength=-2.5` reaches the service and that values below `-5`, above `5`, `NaN`, and infinities receive HTTP 422.

- [ ] **Step 2: Run route tests and verify RED**

Run: `/home/simpletuner/SimpleTuner/.venv/bin/python -m pytest -q tests/test_checkpoint_inference_routes.py`

Expected: FAIL because `InferenceSettings` does not expose or constrain `lora_strength`.

- [ ] **Step 3: Add the Pydantic field**

Add to `InferenceSettings`:

```python
lora_strength: float = Field(1.0, ge=-5.0, le=5.0, allow_inf_nan=False)
```

- [ ] **Step 4: Add service-level normalization tests and implementation**

Test direct `start()` and `generate()` service calls with omitted strength, valid negative strength, non-numeric values, infinities, and out-of-range values. Add a focused helper that copies settings, resolves the default to `1.0`, converts to float, rejects non-finite/out-of-range values with `CheckpointInferenceServiceError`, and returns normalized settings. Invoke it before payload creation or interactive command dispatch.

- [ ] **Step 5: Run route and service tests GREEN**

Run: `/home/simpletuner/SimpleTuner/.venv/bin/python -m pytest -q tests/test_checkpoint_inference_routes.py tests/test_checkpoint_inference_service.py`

Expected: all tests pass.

### Task 2: Browser control and request serialization

**Files:**
- Modify: `simpletuner/static/js/modules/checkpoints.js`
- Modify: `simpletuner/templates/checkpoints_tab.html`
- Test: `tests/js/checkpoints_inference.test.js`

- [ ] **Step 1: Write failing Jest tests**

Assert the form defaults to `1.0`, initial requests serialize negative `lora_strength`, empty/invalid local values resolve to `1.0`, and keep-loaded interactive requests serialize the newly changed strength.

- [ ] **Step 2: Run Jest and verify RED**

Run: `npm test -- --runInBand tests/js/checkpoints_inference.test.js`

Expected: FAIL because `lora_strength` is absent.

- [ ] **Step 3: Implement browser state and serialization**

Initialize `inference.form.lora_strength` to `1.0`. Add a helper returning a finite value clamped only for local HTML-state safety, and include it in `inferenceSettings()` so initial and interactive requests share identical behavior.

- [ ] **Step 4: Add the synchronized UI controls**

Add a `LoRA strength` generation setting with:

```html
<input type="range" min="-5" max="5" step="0.05" x-model.number="inference.form.lora_strength">
<input type="number" min="-5" max="5" step="0.05" x-model.number="inference.form.lora_strength">
```

Place it near Seed, Steps, CFG, and Resolution and describe `1.0` as normal, `0` as disabled, and negative values as inverse influence.

- [ ] **Step 5: Run Jest GREEN**

Run: `npm test -- --runInBand tests/js/checkpoints_inference.test.js`

Expected: all tests pass.

### Task 3: Worker application and reproducibility metadata

**Files:**
- Modify: `simpletuner/inference.py`
- Test: `tests/test_checkpoint_inference_worker.py`
- Test: `tests/test_validation_adapters.py`

- [ ] **Step 1: Write failing worker tests**

Assert `CheckpointInferenceRuntime.generate()` passes `adapter_strength=-3.25` to `validate_prompt`, defaults to `1.0`, and records the resolved value in each output's effective settings. Extend the keep-loaded test so the second command changes strength without reconstructing the runtime.

- [ ] **Step 2: Run worker tests and verify RED**

Run: `/home/simpletuner/SimpleTuner/.venv/bin/python -m pytest -q tests/test_checkpoint_inference_worker.py tests/test_validation_adapters.py`

Expected: FAIL because the worker currently forwards prompt-library strength only.

- [ ] **Step 3: Implement runtime forwarding**

Resolve and defensively validate `settings["lora_strength"]`, pass it as `adapter_strength` to `validate_prompt`, and add it to `effective_settings`. Do not alter validation adapter configuration or assistant/Turbo adapter stacks.

- [ ] **Step 4: Run worker and adapter tests GREEN**

Run: `/home/simpletuner/SimpleTuner/.venv/bin/python -m pytest -q tests/test_checkpoint_inference_worker.py tests/test_validation_adapters.py`

Expected: all tests pass, including assistant-adapter isolation.

### Task 4: Follow-up issue, deployment, and verification

**Files:**
- Deploy the modified source files from the feature worktree to `/home/simpletuner/SimpleTuner`.

- [ ] **Step 1: Open the follow-up issue**

Create an issue in `whitejt2/SimpleTuner` titled `Checkpoint inference: support per-checkpoint LoRA strengths in batch runs`, describing a future checkpoint-name-to-strength map while retaining the global setting.

- [ ] **Step 2: Run the full focused suite**

Run all modified Python test modules and `tests/js/checkpoints_inference.test.js`, then run `git diff --check`.

- [ ] **Step 3: Deploy with byte parity**

Copy only modified source and test files into the production checkout, verify SHA-256 parity for source files, and restart the SimpleTuner server without touching checkpoint 300 or datasets.

- [ ] **Step 4: Smoke-test the live UI/API**

Confirm `/web` is reachable, the LoRA control renders in the checkpoint inference modal, valid negative values serialize, invalid API values are rejected, and no trainer/inference worker remains active.

- [ ] **Step 5: Commit the implementation**

Commit the feature worktree changes with a focused feature commit after fresh verification.

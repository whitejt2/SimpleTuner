# Sapiens2 Dense Task Model Dispatch Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Load every pinned Sapiens2 dense checkpoint with its dedicated task class and complete the requested 512px, 1,000-step Krea2 training run with identity, Pointmap, Segmentation, and Normal anchors.

**Architecture:** Keep model selection inside `Sapiens2DenseTeacherManager`, where the pinned task specification already exists. Replace backbone-only `AutoModel` loading with a closed task-to-class mapping, verify the three requested real checkpoints, then launch and monitor the existing saved configuration without altering its training parameters.

**Tech Stack:** Python 3.13, PyTorch, Transformers 5.15, unittest, SimpleTuner server/Accelerate, Git worktrees.

---

### Task 1: Add task-specific model dispatch

**Files:**
- Modify: `tests/test_dense_anchors.py`
- Modify: `simpletuner/helpers/training/dense_anchors.py`

- [ ] **Step 1: Write the failing dispatch test**

Add a test that loops over all five `DenseTask` values, patches the corresponding dedicated Transformers class's `from_pretrained`, makes `AutoModel.from_pretrained` fail if called, invokes `_load_model(..., task=task.value)`, and asserts the dedicated loader received the repository and checkpoint arguments.

```python
classes = {
    DenseTask.POSE: transformers.Sapiens2ForPoseEstimation,
    DenseTask.SEG: transformers.Sapiens2ForSemanticSegmentation,
    DenseTask.NORMAL: transformers.Sapiens2ForNormalEstimation,
    DenseTask.POINTMAP: transformers.Sapiens2ForPointmapEstimation,
    DenseTask.MATTING: transformers.Sapiens2ForImageMatting,
}
for task, model_class in classes.items():
    marker = object()
    with mock.patch.object(model_class, "from_pretrained", return_value=marker) as loader:
        result = Sapiens2DenseTeacherManager._load_model("repo", task=task.value, revision="pinned")
    self.assertIs(marker, result)
    loader.assert_called_once_with("repo", revision="pinned")
```

- [ ] **Step 2: Run the regression and verify RED**

Run: `/home/simpletuner/SimpleTuner/.venv/bin/python -m unittest tests.test_dense_anchors.DenseTeacherManagerTests.test_default_loader_dispatches_every_dense_task_to_its_dedicated_class -v`

Expected: FAIL because the current implementation calls `AutoModel.from_pretrained`.

- [ ] **Step 3: Implement the closed dispatch mapping**

Change `_load_model` to pop and normalize `task`, import the five dedicated Sapiens2 classes lazily, select from an explicit `DenseTask` mapping, and call that class's `from_pretrained`. Change `load` to pass `task=spec.task` into the loader.

```python
task = DenseTask(kwargs.pop("task"))
model_classes = {
    DenseTask.POSE: Sapiens2ForPoseEstimation,
    DenseTask.SEG: Sapiens2ForSemanticSegmentation,
    DenseTask.NORMAL: Sapiens2ForNormalEstimation,
    DenseTask.POINTMAP: Sapiens2ForPointmapEstimation,
    DenseTask.MATTING: Sapiens2ForImageMatting,
}
return model_classes[task].from_pretrained(repo_id, **kwargs)
```

- [ ] **Step 4: Verify GREEN and manager propagation**

Update the injected-loader test to assert `kwargs["task"]` equals the asset task. Run all dense-anchor tests and expect 37 or more passing tests with no failures.

- [ ] **Step 5: Commit**

Commit the production and regression files as `fix: load Sapiens2 dense task heads`.

### Task 2: Verify real requested checkpoints

**Files:**
- No repository changes expected.

- [ ] **Step 1: Load the real Pointmap checkpoint locally**

Use the configured Hugging Face cache and pinned revision to load through `Sapiens2DenseTeacherManager`; assert the model class is `Sapiens2ForPointmapEstimation` and one dataset image produces a finite three-channel target.

- [ ] **Step 2: Repeat for Segmentation and Normal**

Assert `Sapiens2ForSemanticSegmentation` produces an integer label map and `Sapiens2ForNormalEstimation` produces a finite three-channel map. Unload between tasks to keep peak VRAM within the 16 GB card.

- [ ] **Step 3: Run automated verification**

Run the full dense/identity test modules and the full Python suite. Review the branch diff and commit state.

### Task 3: Promote and run training

**Files:**
- Existing saved configuration and output directory only; do not edit training parameters.

- [ ] **Step 1: Fast-forward local `main` and restart one server**

Merge the reviewed feature branch into `main`, stop the confirmed port-owning server, restart it through `/home/simpletuner/.local/bin/simpletuner-server-background`, and verify HTTP 200 from `/web/trainer`.

- [ ] **Step 2: Confirm launch invariants**

Inspect the generated command and require `resolution=512`, `max_train_steps=1000`, identity enabled, and exactly `seg`, `normal`, and `pointmap` dense tasks.

- [ ] **Step 3: Launch and monitor**

Submit the saved `krea2.peft-lora-compile` environment through the local server. Monitor dense preflight, model loading, step progress, checkpoints, validation, and GPU/process health. Diagnose and correct in-scope failures while preserving the requested setup.

- [ ] **Step 4: Prove completion**

Require a successful terminal job status, log evidence of optimizer step 1,000, and final LoRA/checkpoint artifacts in `/home/simpletuner/.simpletuner/output/examples/krea2.peft-lora-compile`. Only then mark the persistent goal complete.

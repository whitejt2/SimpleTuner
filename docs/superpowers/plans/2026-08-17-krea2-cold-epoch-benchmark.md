# KREA2 1024 Cold-Epoch Benchmark Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the existing KREA2 experimental environment with a disk-bounded, one-epoch 1024px benchmark that retains permanent KREA2/Turbo/Sapiens2 assets but regenerates every run-specific artifact.

**Architecture:** Permanent model repositories live in the global Hugging Face cache, while every generated text, VAE, identity, dense-target, checkpoint, validation, and W&B artifact lives beneath a new benchmark output directory. A strict repository allowlist protects the required inputs and makes disk cleanup independently verifiable before the new environment is exposed to SimpleTuner.

**Tech Stack:** SimpleTuner JSON environments, Hugging Face Hub cache, WSL2/ext4, PowerShell, Git, W&B.

---

### Task 1: Record and stop the old environment

**Files:**
- Inspect: `/home/simpletuner/.simpletuner/config/KREA2-PEFT-Experimental/config.json`
- Inspect: `/home/simpletuner/.simpletuner/output/examples/krea2.peft-lora-compile`

- [ ] Confirm no `train.py`, `accelerate launch`, or `simpletuner/inference.py` process is active.
- [ ] Record `du -sh` for `/home/simpletuner/.cache/huggingface/hub` and `/home/simpletuner/.simpletuner/output`.
- [ ] Stop only the PID-file-owned SimpleTuner server through `/home/simpletuner/.local/bin/simpletuner-server-background stop` so its config store cannot observe a half-written environment.
- [ ] Verify port 8080 has no listener before mutating config directories.

### Task 2: Preserve the exact permanent model allowlist

**Files:**
- Move from: `/home/simpletuner/.simpletuner/output/examples/krea2.peft-lora-compile/cache/models--facebook--sapiens2-{pretrain,seg,normal,pointmap}-1b`
- Move to: `/home/simpletuner/.cache/huggingface/hub/`
- Download: `TheDivergentAI/krea2-turbo-distill-lora:krea2_turbo_distill_r128.safetensors`

- [ ] Resolve every source and destination to an absolute path under its declared cache root.
- [ ] Remove only the tiny incomplete global Pretrain/Pointmap cache entries after verifying the complete output-scoped replacements are 1 GiB or larger.
- [ ] Move the complete Pretrain, Seg, Normal, and Pointmap repository directories to the global Hugging Face cache on the same ext4 filesystem.
- [ ] Download the exact Turbo LoRA filename into `/home/simpletuner/.cache/huggingface/hub` using stored Hugging Face authentication.
- [ ] Run `hf_hub_download(..., local_files_only=True)` for all five retained external repositories and verify that every exact file/revision resolves without network access.

### Task 3: Delete old artifacts and unneeded models

**Files:**
- Stage: `/home/simpletuner/.simpletuner/config/KREA2-1024-Cold-Epoch-Benchmark/config.json`
- Stage: `/home/simpletuner/.simpletuner/config/KREA2-1024-Cold-Epoch-Benchmark/multidatabackend-krea2-1024.json`
- Delete: `/home/simpletuner/.simpletuner/output`
- Delete: `/home/simpletuner/.simpletuner/config/KREA2-PEFT-Experimental`
- Delete: `E:\SimpleTuner\validation-images`
- Delete: prior local W&B run directories below `/home/simpletuner/.simpletuner`
- Delete from HF cache: every `models--*` directory except the explicit allowlist

- [ ] Copy the known-working old KREA2 JSON and backend into the new benchmark directory before deleting any old config or output path.
- [ ] Enumerate the exact Hugging Face model cache directory names immediately before deletion.
- [ ] Preserve only:
  - `models--krea--Krea-2-Raw`
  - `models--TheDivergentAI--krea2-turbo-distill-lora`
  - `models--facebook--sapiens2-pretrain-1b`
  - `models--facebook--sapiens2-seg-1b`
  - `models--facebook--sapiens2-normal-1b`
  - `models--facebook--sapiens2-pointmap-1b`
- [ ] Resolve each deletion target and reject any target equal to `/home`, `/home/simpletuner`, `/home/simpletuner/.cache`, `/home/simpletuner/.simpletuner`, `E:\`, or `E:\SimpleTuner`.
- [ ] Delete the resolved targets and report reclaimed disk space. The deleted material is recoverable only by re-download or retraining.
- [ ] Verify the dataset, source repository, `.venv`, global defaults, and six allowed model repositories still exist.

### Task 4: Create the new benchmark environment

**Files:**
- Create: `/home/simpletuner/.simpletuner/config/KREA2-1024-Cold-Epoch-Benchmark/config.json`
- Create: `/home/simpletuner/.simpletuner/config/KREA2-1024-Cold-Epoch-Benchmark/multidatabackend-krea2-1024.json`

- [ ] Edit the staged copies with `apply_patch`; do not regenerate or transform the JSON with a formatter.
- [ ] Set the environment output to `/home/simpletuner/.simpletuner/output/benchmarks/krea2-1024-cold-epoch` and `cache_dir` to `/home/simpletuner/.cache/huggingface/hub`.
- [ ] Set `resolution=1024`, backend `resolution=1024`, `num_train_epochs=1`, `max_train_steps=0`, batch size 1, and no repeats.
- [ ] Set `report_to=wandb`, project `krea2-cold-start-benchmark`, and run `krea2-1024-sapiens2-cold-epoch`.
- [ ] Enable Identity with `/home/simpletuner/.simpletuner/datasets/@k999llyk` and pinned Sapiens2 Pretrain 1B.
- [ ] Enable Dense Anchors for exactly `seg,normal,pointmap` and pinned 1B assets; leave Pose and Matting disabled.
- [ ] Set `validation_adapter_path=TheDivergentAI/krea2-turbo-distill-lora:krea2_turbo_distill_r128.safetensors`, adapter-only mode, Turbo flavour, strength 1, 8 steps, guidance 0, resolution 1024x1024, and interval 100.
- [ ] Set checkpoint interval 100, bounded retention, and `lora_format=comfyui`.
- [ ] Keep every run-specific cache directory absent until job launch.

### Task 5: Validate and expose the benchmark

**Files:**
- Verify: both new JSON files
- Verify: SimpleTuner configuration parser and server API

- [ ] Parse both files as JSON and assert the complete invariant list from the design using an independent read-only verification command.
- [ ] Convert the configuration through SimpleTuner's field/CLI mapping and parser to catch unknown, missing, or mutually exclusive values.
- [ ] Confirm 138 images and 138 captions remain in the dataset.
- [ ] Confirm the new output directory does not exist and only the six allowed model repositories are present.
- [ ] Restart the background server and require HTTP 200 from `/health`, `/web/trainer`, and the environments/config endpoint.
- [ ] Confirm the new environment appears in the live UI and the old experimental environment does not.
- [ ] Detect W&B authentication without printing credentials. If absent, restart the server with `WANDB_MODE=offline` and verify the worker will inherit it.
- [ ] Commit the completed operational record and merge it into `main`; push `main` to `origin`.

### Task 6: Launch and measure the cold epoch

**Files:**
- Generate: `/home/simpletuner/.simpletuner/output/benchmarks/krea2-1024-cold-epoch/`
- Observe: `/home/simpletuner/.simpletuner/server.log` and the submitted job log

- [ ] Record an ISO-8601 UTC start timestamp immediately before submitting the benchmark job.
- [ ] Submit `KREA2-1024-Cold-Epoch-Benchmark` through the local server without changing its saved parameters.
- [ ] Monitor preprocessing, identity/dense target generation, teacher loading/quantization, optimizer steps, validation at step 100, checkpointing at step 100, and final save.
- [ ] Require a successful terminal state after exactly one epoch and approximately 138 optimizer steps.
- [ ] Record the terminal UTC timestamp, total wall-clock duration, per-phase timings available from logs/W&B, peak disk usage, and final artifact paths.
- [ ] Report the benchmark results; do not call the persistent goal complete before this evidence exists.

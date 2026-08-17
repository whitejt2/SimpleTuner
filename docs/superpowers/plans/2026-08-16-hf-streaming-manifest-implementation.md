# Hugging Face Streaming Manifest Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make Hugging Face streaming datasets usable for deterministic, bounded image training and aspect-ratio bucketing without materializing an unbounded dataset.

**Architecture:** A versioned local manifest is built by consuming at most an explicit sample/time bound from the iterable dataset. It stores stable row identities and only the metadata required for selection/bucketing. Training reopens the same dataset revision and resolves manifest entries deterministically. Distributed ranks share one atomic manifest.

**Tech Stack:** Hugging Face Datasets iterable datasets, SimpleTuner data backends/metadata backends, Dataset WebUI, `unittest`, Jest, Selenium.

---

### Task 1: Extend backend configuration with bounded streaming fields

**Files:**
- Modify: `simpletuner/helpers/data_backend/config/image.py`
- Modify: `simpletuner/helpers/data_backend/builders/huggingface.py`
- Modify: `tests/test_backend_config.py`
- Modify: `tests/test_backend_builders.py`

- [ ] Add failing tests for dataset config/subset, split, revision, streaming seed, manifest sample limit, optional time limit, refresh policy, and required bound validation.
- [ ] Test round-trip serialization and backward compatibility for existing non-streaming configs.
- [ ] Reject streaming bucketing when neither a reusable manifest nor an explicit finite bound is supplied.
- [ ] Implement canonical fields and pass them exactly once through the builder.
- [ ] Run `.venv/bin/python -m unittest -v tests.test_backend_config tests.test_backend_builders`.

Proposed commit: `feat: configure bounded Hugging Face streaming`

### Task 2: Build a deterministic versioned manifest

**Files:**
- Create: `simpletuner/helpers/data_backend/huggingface_manifest.py`
- Create: `tests/test_huggingface_streaming_manifest.py`

- [ ] Write failing tests using fake iterable datasets for deterministic shuffle/selection, exact sample bound, time-bound stop, stable row keys, duplicate handling, schema/version metadata, dataset revision/config/split identity, and no full-dataset `len()` call.
- [ ] Test atomic temp-write/rename, interrupted build cleanup, corruption rejection, lock contention, rank-zero build/barrier, and reuse versus refresh.
- [ ] Implement `StreamingManifestSpec`, `StreamingManifestEntry`, `StreamingManifest`, and `StreamingManifestBuilder` with injected clock/heartbeat.
- [ ] Store no image bytes and no private token; retain only safe row locator/fingerprint, dimensions, caption-presence metadata, and source identity needed to reopen rows.
- [ ] Emit progress/rate/elapsed/current bound heartbeat at least every 30 seconds.
- [ ] Run `.venv/bin/python -m unittest -v tests.test_huggingface_streaming_manifest`.

Proposed commit: `feat: build deterministic streaming manifests`

### Task 3: Teach the data backend to list/read manifest entries

**Files:**
- Modify: `simpletuner/helpers/data_backend/huggingface.py`
- Create: `tests/test_huggingface_streaming.py`

- [ ] Add failing tests replacing the current “Cannot list files in streaming mode” behavior: `list_files`, `read`, `read_image`, batched reads, `get_dataset_item`, and `__len__` must operate over the bounded manifest.
- [ ] Test iterator restart, skipped/bad rows, deterministic row resolution, dataset revision drift, retry exhaustion, and offline reuse errors.
- [ ] Implement a manifest-indexed access layer without mutating a shared one-shot iterator. If a source cannot resolve stable row identities, fail preflight with remediation instead of returning wrong samples.
- [ ] Preserve existing non-streaming behavior exactly.
- [ ] Run `.venv/bin/python -m unittest -v tests.test_huggingface_streaming tests.test_backend_builders`.

Proposed commit: `feat: read bounded Hugging Face streaming samples`

### Task 4: Build aspect buckets from the manifest

**Files:**
- Modify: `simpletuner/helpers/metadata/backends/huggingface.py`
- Modify: `tests/test_huggingface_metadata_backend.py`

- [ ] Add failing tests replacing the current streaming-bucket warning with deterministic bucket creation from manifest dimensions.
- [ ] Test bucket counts, repeats, minimum-size filtering, unavailable dimensions requiring bounded probe/decode, manifest invalidation, resume, and rank agreement.
- [ ] Implement manifest iteration through the same metadata/bucket API used by finite backends; do not create a second sampler.
- [ ] Run `.venv/bin/python -m unittest -v tests.test_huggingface_metadata_backend tests.test_huggingface_streaming_manifest`.

Proposed commit: `feat: bucket streaming datasets from manifests`

### Task 5: Expose Dataset UI and preflight status

**Files:**
- Modify: `simpletuner/templates/components/dataloader/sections/storage.html`
- Modify: `simpletuner/templates/components/dataloader/sections/storage_body.html`
- Modify: `simpletuner/simpletuner_sdk/server/routes/datasets.py`
- Modify: `simpletuner/simpletuner_sdk/server/services/dataset_service.py`
- Modify: `simpletuner/simpletuner_sdk/server/services/experimental_registry.py`
- Modify: `tests/js/dataset_management.test.js`
- Modify: `tests/test_webui_e2e.py`

- [ ] Add tests showing streaming-only controls conditionally, requiring a bound, displaying projected manifest/cache state, and preserving dataset config/subset/revision.
- [ ] Add Selenium coverage for creating, saving, reopening, and preflighting a streaming dataset.
- [ ] Display manifest progress and errors; never freeze the page during a long build.
- [ ] Mark Projects readiness from actual dataset config/manifest status while linking edits to Dataset.
- [ ] Run the targeted Jest, Selenium, and Python route/config tests.

Proposed commit: `feat(ui): configure bounded streaming manifests`

### Task 6: Document and verify

**Files:**
- Modify: `documentation/DATALOADER.md`
- Modify: translated `DATALOADER` variants for `zh`, `ja`, `pt-BR`, `es`, and `hi`

- [ ] Document determinism limits, explicit bounds, storage, refresh/invalidation, dataset revisions, captions/images, distributed behavior, and failure recovery.
- [ ] Run an online smoke test against a small public streaming dataset with a tiny bound, then rerun offline from the manifest where supported.
- [ ] Verify no unbounded iteration and no token/path leakage in manifest or logs.
- [ ] Run focused tests and the full unit suite.

Proposed commit: `docs: explain bounded Hugging Face streaming`

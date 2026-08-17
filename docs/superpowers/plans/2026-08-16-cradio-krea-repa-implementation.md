# C-RADIO Krea REPA Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Train Krea 2 LoRAs with existing DiT REPA using NVIDIA C-RADIOv4-H through a stable Hugging Face/Transformers loader, while leaving U-REPA disabled.

**Architecture:** Extract teacher loading/normalization/feature selection behind a shared vision-provider interface. `CrepaRegularizer` consumes the provider instead of hardcoding DINO/Qwen branches. Krea exposes selected transformer states as it already does. A versioned preset enables `radio:c-radio_v4-h:adaptor=siglip2-g` and safely merges into a private active config.

**Tech Stack:** PyTorch, Transformers/Hugging Face Hub, SimpleTuner CREPA, Krea 2 transformer, `unittest`.

---

### Task 1: Specify the provider URI and capability contract

**Files:**
- Create: `simpletuner/helpers/training/vision_providers.py`
- Create: `tests/test_vision_providers.py`

- [ ] Write failing tests for parsing legacy DINO/Qwen values and `radio:c-radio_v4-h:adaptor=siglip2-g`; reject unknown provider/model/adaptor and malformed duplicate options.
- [ ] Test a protocol exposing `load()`, `preprocess(images)`, `forward_features(images)`, `hidden_size`, `image_size`, `dtype`, and `close()`.
- [ ] Run `.venv/bin/python -m unittest -v tests.test_vision_providers`; expect import failure.
- [ ] Implement immutable `VisionProviderSpec`, parser, registry/factory, and an injected loader seam. Preserve legacy behavior through adapters, not branches in CREPA.
- [ ] Require providers to return a normalized `[batch, tokens, channels]` tensor and explicit metadata; never guess adaptor output shape silently.
- [ ] Rerun the focused test.

Proposed commit: `refactor: introduce vision teacher provider contract`

### Task 2: Implement the C-RADIOv4-H provider

**Files:**
- Modify: `simpletuner/helpers/training/vision_providers.py`
- Modify: `tests/test_vision_providers.py`
- Modify: dependency metadata only if the installed Transformers version lacks required support

- [ ] Add failing mocked tests asserting repository `nvidia/C-RADIOv4-H`, revision passthrough, local cache reuse, BF16/eval/no-grad teacher parameters, `siglip2-g` adaptor selection, expected token shape, normalization, device moves, and cleanup.
- [ ] Add a gated network smoke test that is skipped unless `SIMPLETUNER_RUN_MODEL_DOWNLOAD_TESTS=1`; never download the model in normal unit tests.
- [ ] Implement the loader through `AutoModel.from_pretrained`/the model's supported Transformers interface. Do not use mutable Torch Hub source execution.
- [ ] Raise actionable errors for missing access, incompatible Transformers versions, unknown adaptor, and insufficient memory; do not fall back to DINO.
- [ ] Run `.venv/bin/python -m unittest -v tests.test_vision_providers`.

Proposed commit: `feat: add C-RADIOv4-H vision provider`

### Task 3: Refactor CREPA to consume providers

**Files:**
- Modify: `simpletuner/helpers/training/crepa.py`
- Modify: `simpletuner/helpers/models/common.py`
- Modify: `tests/test_crepa.py`

- [ ] Add failing tests proving old encoder strings preserve output, a C-RADIO provider is instantiated once, adaptor tokens reach `compute_loss`, provider cleanup occurs, and load/forward errors remain fatal when enabled.
- [ ] Run `.venv/bin/python -m unittest -v tests.test_crepa`; capture the expected failures.
- [ ] Replace `_load_encoder` and `_forward_encoder` provider-specific branches with the factory and provider methods. Keep CREPA scheduling/projection/loss behavior intact.
- [ ] Keep `_init_crepa_regularizer` responsible for lifecycle wiring; do not add a second REPA loss path.
- [ ] Assert Krea uses `CrepaRegularizer` only. Reject `urepa_enabled=true` for Krea with a clear validation error because U-REPA is UNet-only.
- [ ] Rerun `tests.test_crepa` plus Krea model tests.

Proposed commit: `feat: run CREPA through shared vision providers`

### Task 4: Expose precise fields and validation in the UI

**Files:**
- Modify: `simpletuner/simpletuner_sdk/server/services/field_registry/sections/loss.py`
- Modify: `simpletuner/helpers/models/krea2/model.py`
- Verify: `simpletuner/helpers/configuration/cmd_args.py` consumes the new field definitions without a parser fork
- Modify: `tests/test_config_field_validation.py`
- Modify: `tests/test_config.py`
- Modify: `tests/test_experimental_registry.py`

- [ ] Write failing tests for provider URI validation, Krea/U-REPA rejection, default-off semantics, and registry readiness.
- [ ] Change help text from DINO/Qwen-only language to the provider URI contract and provide the C-RADIO Krea example.
- [ ] Preserve the existing `crepa_encoder`/`crepa_model` compatibility alias; do not create duplicate canonical state.
- [ ] Register Krea's CREPA/U-REPA compatibility validator beside the existing Krea model validation and prove the generated CLI parser accepts the provider URI.
- [ ] Mark the C-RADIO Projects entry `equivalent` only if upstream later supplies the same behavior; initially report fork ownership accurately.
- [ ] Run focused config and registry tests.

Proposed commit: `feat(ui): configure C-RADIO-backed REPA`

### Task 5: Add the versioned Krea preset and safe active-config merge

**Files:**
- Create: `config/examples/krea2/krea2-peft-cradio-sapiens-v1.json`
- Create: `scripts/merge_krea_experimental_preset.py`
- Create: `tests/test_krea_experimental_preset.py`

- [ ] Write failing tests that load the preset, validate Krea model family, enable CREPA with the exact C-RADIO URI, keep U-REPA off, and reject private/local values.
- [ ] Test merge behavior against a fixture containing private dataset/output paths, NF4 quantization, optimizer, credentials, and unrelated validation settings. Those values must survive unchanged.
- [ ] Test timestamped backup creation and atomic replacement before modifying the active config.
- [ ] Implement an allowlisted merge that changes only versioned experimental keys and prints a redacted diff.
- [ ] Run `.venv/bin/python -m unittest -v tests.test_krea_experimental_preset`.

Proposed commit: `feat: add versioned Krea experimental preset`

### Task 6: Document and benchmark

**Files:**
- Modify: `documentation/OPTIONS.md`
- Modify: `documentation/experimental/IMAGE_REPA.md`
- Modify: `documentation/experimental/IMAGE_REPA.{zh,ja,pt-BR,es,hi}.md`
- Update: translated `OPTIONS` variants

- [ ] Document model/adaptor, cache behavior, access errors, VRAM expectations, Krea DiT compatibility, and why U-REPA stays disabled.
- [ ] Run disabled-feature throughput comparison; require no more than 5% regression.
- [ ] Run a short Krea/NF4 smoke test first, then include this feature in the final 50-step hardware gate.
- [ ] Confirm enabled-provider failures stop training rather than silently falling back.
- [ ] Run `.venv/bin/python -m unittest -v tests.test_vision_providers tests.test_crepa tests.test_krea_experimental_preset` and the full suite.

Proposed commit: `docs: document C-RADIO REPA for Krea`

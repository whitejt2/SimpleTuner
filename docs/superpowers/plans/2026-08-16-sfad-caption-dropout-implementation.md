# sFAD Caption Dropout Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add deterministic semantic-frequency-aware caption dropout that protects configured multi-word triggers and remains compatible with cached text embeddings after text encoders are unloaded.

**Architecture:** Dataset captions are analyzed once into versioned token/co-occurrence statistics. A longest-match phrase scanner protects trigger spans. Because embeddings may be cached before training, the precompute phase materializes a bounded deterministic set of caption variants and embeddings; collate selects a variant by sample identity, epoch, optimizer step, and seed.

**Tech Stack:** Python text processing, SimpleTuner caption metadata/collate pipeline, embedding cache, `unittest`.

---

### Task 1: Specify deterministic token and phrase behavior

**Files:**
- Create: `simpletuner/helpers/training/sfad.py`
- Create: `tests/test_sfad_caption_dropout.py`

- [x] Write failing tests for Unicode normalization, punctuation, repeated words, empty captions, token frequency, pair co-occurrence, deterministic seed behavior, and probability bounds.
- [x] Add overlapping trigger tests such as `red`, `red fox`, and `red fox style`; require longest match and preserve the complete matched span.
- [x] Test case-sensitivity configuration and no substring matching inside unrelated words.
- [x] Implement pure `CaptionStatistics`, `ProtectedPhraseMatcher`, and `SFADPolicy` classes with a versioned serialization format.
- [x] Run `.venv/bin/python -m unittest -v tests.test_sfad_caption_dropout`.

Proposed commit: `feat: implement deterministic sFAD policy`

### Task 2: Build and cache dataset statistics

**Files:**
- Modify: `simpletuner/helpers/metadata/backends/caption.py`
- Modify: `simpletuner/helpers/training/sfad.py`
- Modify: `tests/test_sfad_caption_dropout.py`
- Modify: caption metadata backend tests

- [x] Add failing tests for statistics keyed by dataset/caption fingerprint, policy version, tokenizer settings, protected triggers, and distributed rank-zero build.
- [x] Test atomic writes, corruption/invalidation, bounded memory, streaming-manifest input, and a heartbeat at least every 30 seconds.
- [x] Implement a deterministic two-pass or bounded-counter build appropriate to the configured finite dataset/manifest.
- [x] Never log raw private captions at normal verbosity.
- [x] Run sFAD and caption backend tests.

Proposed commit: `feat: cache sFAD caption statistics`

### Task 3: Precompute deterministic embedding variants

**Files:**
- Modify: `simpletuner/helpers/training/collate.py`
- Modify: text embedding cache modules selected by `compute_single_embedding`
- Modify: `tests/test_collate.py`
- Modify: `tests/test_sfad_caption_dropout.py`

- [x] Add failing tests for a bounded variant count, stable variant IDs, protected triggers in every variant, nonempty fallback, duplicate collapse, and deterministic selection by `(seed, epoch, sample_id)`.
- [x] Test embeddings can be selected after text encoders are unloaded and across checkpoint resume/distributed ranks.
- [x] Generate caption variants during embedding precompute and store their embeddings under a versioned sample/variant key.
- [x] Replace only the existing caption-dropout decision around `collate.py`; preserve ordinary dropout behavior when sFAD is disabled.
- [x] Run `.venv/bin/python -m unittest -v tests.test_sfad_caption_dropout tests.test_collate`.

Proposed commit: `feat: select cached sFAD embedding variants`

### Task 4: Fields, Dataset UI, Projects, and documentation

**Files:**
- Modify: `simpletuner/simpletuner_sdk/server/services/field_registry/sections/advanced.py`
- Modify: `simpletuner/simpletuner_sdk/server/services/field_registry/sections/data.py`
- Verify: `simpletuner/helpers/configuration/cmd_args.py`
- Modify: `simpletuner/templates/components/dataloader/sections/captions.html`
- Modify: `simpletuner/templates/components/dataloader/sections/captions_body.html`
- Modify: `simpletuner/simpletuner_sdk/server/services/experimental_registry.py`
- Modify: `tests/js/dataset_management.test.js`
- Modify: `tests/test_webui_e2e.py`
- Modify: `documentation/DATALOADER.md` and translated variants
- Modify: `documentation/OPTIONS.md` and translated variants

- [x] Add tests for global disabled default, strength/minimum/maximum probability, statistics scope, variant limit, seed, protected phrase list, and conflict with ordinary caption dropout.
- [x] Add UI validation/preview that demonstrates protected longest-match phrases without saving raw preview content elsewhere.
- [x] Add Selenium coverage for save/reopen/preview and canonical Projects deep-link.
- [x] Document precompute cost, embedding storage multiplier, determinism, phrase matching, and streaming-manifest interaction.
- [x] Run focused Python/Jest/Selenium tests, disabled-overhead benchmark, and full suite.

Proposed commit: `docs: expose semantic frequency-aware caption dropout`

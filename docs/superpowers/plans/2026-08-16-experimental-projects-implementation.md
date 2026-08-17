# Experimental Projects Catalog Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a Projects tab that catalogs only fork-specific experimental features and shows their configuration, readiness, upstream lifecycle, documentation, and issue links without becoming a second config store.

**Architecture:** A typed server-side experimental registry references canonical field keys already owned by Environment/Dataset/Checkpoint configuration. A read-only catalog API derives feature status and preflight results. HTMX renders compact cards and one detail panel; actions deep-link to authoritative configuration tabs.

**Tech Stack:** Python dataclasses/enums, SimpleTuner SDK routes/services, Jinja/HTMX/Alpine, `unittest`, Jest, Selenium.

---

### Task 1: Define and test the experimental registry contract

**Files:**
- Create: `simpletuner/simpletuner_sdk/server/services/experimental_registry.py`
- Create: `tests/test_experimental_registry.py`

- [ ] Write failing tests for unique slugs, valid canonical field references, stable ordering, lifecycle values (`missing`, `partial`, `equivalent`, `deprecated`, `retired`), capability requirements, documentation/issue URLs, and zero embedded config values.
- [ ] Run `.venv/bin/python -m unittest -v tests.test_experimental_registry`; expect import failure.
- [ ] Implement `ExperimentalFeature`, `UpstreamLifecycle`, `FeatureReadiness`, and `ExperimentalRegistry`.
- [ ] Add registry entries for C-RADIO REPA, Sapiens2 identity, Sapiens2 dense anchors, bounded HF streaming, W&B diagnostics/artifacts, sFAD, and LoRA weight noise. Entries may report `missing` until their PR lands.
- [ ] Resolve field metadata through the existing field registry rather than duplicating labels, defaults, or validation.
- [ ] Rerun the focused test; expect success.

Proposed commit: `feat: define experimental feature registry`

### Task 2: Add read-only catalog and preflight services

**Files:**
- Create: `simpletuner/simpletuner_sdk/server/services/experimental_projects_service.py`
- Create: `tests/test_experimental_projects_service.py`

- [ ] Write failing tests for `list_features(config)`, `get_feature(slug, config)`, derived enabled state, missing assets, incompatible model family, unavailable dependency, upstream lifecycle, and canonical edit target.
- [ ] Ensure preflight returns structured codes/messages and never downloads models or mutates config.
- [ ] Implement deterministic aggregation over registry entries and injected probes so tests do not require CUDA/network.
- [ ] Add status categories `ready`, `disabled`, `needs_configuration`, `blocked`, and `unavailable`.
- [ ] Run `.venv/bin/python -m unittest -v tests.test_experimental_registry tests.test_experimental_projects_service`.

Proposed commit: `feat: derive experimental feature readiness`

### Task 3: Register Projects as a first-class trainer tab

**Files:**
- Modify: `simpletuner/simpletuner_sdk/server/services/tab_service.py`
- Modify: `simpletuner/simpletuner_sdk/server/routes/web.py`
- Modify: `simpletuner/simpletuner_sdk/server/routes/fields.py`
- Create: `simpletuner/templates/trainer/projects.html`
- Create: `simpletuner/templates/components/projects/catalog.html`
- Create: `simpletuner/templates/components/projects/detail.html`
- Modify: `simpletuner/templates/trainer_htmx.html`
- Create: `tests/test_experimental_projects_routes.py`

- [ ] Write route tests for the tab, catalog fragment, detail fragment, unknown slug 404, and config-aware readiness.
- [ ] Run `.venv/bin/python -m unittest -v tests.test_experimental_projects_routes`; expect failures.
- [ ] Add `PROJECTS` to `TabType` and its `TabConfig`; render a quiet card catalog plus one detail panel using the approved layout A.
- [ ] Make Configure links target the authoritative existing tab/field anchor. Do not add save endpoints or a Projects config file.
- [ ] Rerun route and tab-service tests.

Proposed commit: `feat(ui): add experimental Projects catalog`

### Task 4: Cover reactive behavior in browser tests

**Files:**
- Modify: `tests/js/trainer_navigation.test.js`
- Create: `tests/js/experimental_projects.test.js`
- Modify: `tests/pages/trainer_page.py`
- Modify: `tests/test_webui_e2e.py`

- [ ] Add failing Jest tests for selected-card state, detail replacement, history/deep link, and canonical Configure target.
- [ ] Add failing Selenium coverage that opens Projects, selects two features, verifies only one detail panel, and follows Configure to the correct field.
- [ ] Implement only the minimal Alpine/HTMX behavior required by those tests.
- [ ] Run `npm test -- --runInBand tests/js/experimental_projects.test.js tests/js/trainer_navigation.test.js` using the repository's existing JS test command if its wrapper differs.
- [ ] Run the targeted Selenium case with the documented WebUI E2E command and capture a screenshot artifact on failure.

Proposed commit: `test(ui): cover experimental Projects interactions`

### Task 5: Document ownership and lifecycle

**Files:**
- Create: `documentation/experimental/PROJECTS.md`
- Modify: translated experimental indexes for `zh`, `ja`, `pt-BR`, `es`, and `hi`

- [ ] Explain that Projects lists only fork divergence and is not an environment/project-record manager.
- [ ] Document lifecycle transitions, upstream equivalence review, canonical configuration ownership, and retirement policy.
- [ ] Run documentation link checks and the public-tree scanner.
- [ ] Run `.venv/bin/python -m unittest -v tests.test_experimental_registry tests.test_experimental_projects_service tests.test_experimental_projects_routes`.

Proposed commit: `docs: explain experimental Projects lifecycle`

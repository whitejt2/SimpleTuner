# SimpleTuner Fork Experimental Features Design

**Date:** 2026-08-16

## Purpose

Rebase the maintained fork on current upstream SimpleTuner, preserve the useful intent and tests from the historical bundle without replaying its broad stash, and rebuild the selected divergent features as isolated, tested, upstream-shaped components.

The primary training target is Krea2 PEFT LoRA on a 16 GB NVIDIA GPU. PixelDiT, Flux2 Klein, and metric-triggered checkpointing are outside this program.

## Existing Gaps and Refactoring Boundaries

The new infrastructure is limited to gaps that current upstream abstractions cannot cover cleanly:

- `CrepaRegularizer` owns DINOv2/Qwen loading directly. It cannot configure CRADIO adaptors or share a frozen encoder with evaluation and identity code. Extract model loading/preprocessing into providers while leaving REPA loss and scheduling behavior in the existing regularizer.
- The field registry and custom-section service can render fields, but neither describes fork provenance, upstream equivalence, assets, preflight, or retirement. The experimental registry stores only this missing metadata and points at canonical fields.
- HF streaming reaches `datasets.load_dataset(streaming=True)`, but current file discovery and aspect-bucket paths explicitly reject streaming datasets. Add a manifest-backed indexing layer inside the HF backend rather than a parallel dataloader.
- W&B logging exists in training and validation paths, but artifact lifecycle and derived diagnostics lack a single owner. Consolidate only W&B-specific collection/queue behavior behind the existing tracker boundary.
- The historical anchor code placed large amounts of logic directly in `trainer.py`, `models/common.py`, and one oversized loss-field section. The rebuild keeps orchestration hooks small, moves target/cache/provider logic into focused modules, and generates repetitive field definitions from typed task descriptors.

Do not restore backup files, Angelique-specific hard-coded defaults, obsolete Krea validation loader changes, private research source copies, or duplicate configuration stores. Remove temporary compatibility aliases once repository and active-preset migration tests prove they are unused; do not maintain two implementations of the same provider, target cache, or feature field.

## Source-Control Model

- The maintained fork is `origin`; the authoritative public SimpleTuner repository is the read-only `upstream` remote.
- Preserve the previous fork state as an archival branch and annotated tag before replacing the fork's default branch.
- Rebuild the default branch from current upstream, then carry forward only reviewed local work. Do not apply the historical stash.
- Preserve the historical bundle as evidence. Repair it into a self-contained archival bundle after the new baseline is established.
- Protect the default branch from direct feature development. Each feature uses an issue-linked worktree, branch, focused commits, and pull request into the fork.
- Consume later upstream changes through tested `sync/upstream-<date>` pull requests. Do not rebase published custom history.
- Before any force update, verify the archival branch and tag on the remote, use `--force-with-lease`, and verify the result with a fresh clone.
- Never push to the upstream remote. Never publish secrets, local identity, absolute private paths, raw captions, or machine-specific cache data.

The initial pull-request sequence is:

1. Clean baseline and repository safeguards.
2. Experimental-feature registry and Projects catalog shell.
3. Shared vision-encoder provider, CRADIO REPA, and versioned Krea2 preset.
4. Sapiens2 1B asset management and identity anchoring.
5. Five-task Sapiens2 1B dense anchoring.
6. Bounded Hugging Face dataset streaming.
7. Rich W&B diagnostics and optional artifacts.
8. sFAD caption dropout.
9. LoRA weight noise.

Each pull request must remain independently usable and reversible. The program is deliberately split into separate implementation plans rather than one large cross-cutting plan.

## Experimental-Feature Registry and Projects UI

Projects is a catalog of features maintained by the fork that diverge from upstream. It is not a training-environment hierarchy and does not own configuration values.

Introduce a typed `ExperimentalFeatureDescriptor` registry with:

- stable feature ID, title, summary, category, maturity, and owning issue/documentation links;
- canonical field-registry names used to read and edit configuration;
- dependency and preflight checks;
- upstream relationship: `missing`, `partial`, `equivalent`, `deprecated`, or `retired`;
- migration and retirement notes;
- optional asset, cache, timing, and VRAM status providers.

The first descriptors are CRADIO REPA, Sapiens2 identity, Sapiens2 dense anchors, bounded HF streaming, richer W&B, sFAD, and LoRA weight noise. The superseded Krea2 validation-adapter work is a retired historical entry with no active controls.

The UI uses a quiet catalog plus one detail panel. It supports filters for enabled, needs setup, experimental, and superseded. A card reports `disabled`, `ready`, `missing assets`, `stale cache`, `incompatible model`, `error`, or `upstream superseded` from live configuration and preflight results.

The detail panel shows intent, upstream comparison, the enable switch, a safe preset action, normal and advanced controls, asset/cache actions, latest measured timing and VRAM, documentation, tests, issue link, and retirement state. It edits the same canonical fields shown in the normal Training, Dataset, and Publishing tabs; it must not mirror field values in a second store.

The Projects page groups anchor controls into Representation, Identity, Dense, and Resources sections. Preset changes are previewed before application. Applying the Krea2 anchor preset changes only its experimental fields and preserves datasets, private paths, credentials, output directories, quantization, optimizer, and unrelated validation settings.

## Shared Frozen-Vision Architecture

Create a shared frozen-vision provider layer used by REPA, perceptual evaluation, identity anchoring, and dense-anchor asset preparation. Providers expose model loading, preprocessing, spatial and summary feature extraction, asset identity, device movement, and release through a small common interface.

Instances are keyed by provider, model or checkpoint revision, adaptor, dtype, and device policy. A lifecycle manager prevents duplicate instances, records ownership, and releases or offloads models deterministically. It must never silently select a smaller model or skip an enabled loss after an allocation failure.

Existing DINOv2 and Qwen-VL behavior remains supported through providers. Add:

- NVIDIA CRADIO through `nvidia/C-RADIOv4-H` on Hugging Face;
- Sapiens2 pretrain and dense tasks through official `facebook/sapiens2-*` repositories.

CRADIO uses Transformers `AutoConfig` and `AutoModel` with explicit remote-code consent. The configured adaptor is inserted into `config.adaptor_names` before model loading. It accepts inputs in `[0, 1]`, respects RADIO's valid non-square resolution, runs frozen BF16 inference on CUDA, and returns the selected adaptor's summary and spatial features. The compatibility selector `radio:c-radio_v4-h:adaptor=siglip2-g` maps to the official HF model. Torch Hub is not the default loader.

Public CRADIO configuration uses the existing `crepa_encoder` field plus `crepa_encoder_revision`; the Projects UI renders model and adaptor choices without forcing users to edit the selector string manually.

## Krea2 REPA Preset

Krea2 is a diffusion transformer and uses REPA through the existing `crepa_*` path. U-REPA is for UNets and remains disabled.

The canonical repository preset sets:

```json
{
  "crepa_enabled": true,
  "crepa_block_index": 8,
  "crepa_lambda": 0.5,
  "crepa_encoder": "radio:c-radio_v4-h:adaptor=siglip2-g",
  "crepa_encoder_revision": null,
  "crepa_feature_source": "encoder",
  "crepa_spatial_align": true,
  "urepa_enabled": false
}
```

Existing REPA scheduling, warmup, decay, cutoff, and similarity-threshold controls remain authoritative. The active Krea2 environment receives these values through a previewed merge; its private and performance settings are preserved.

## Sapiens2 1B Assets and Identity Anchor

All Sapiens2 components use 1B checkpoints:

- `facebook/sapiens2-pretrain-1b` for identity;
- `facebook/sapiens2-pose-1b`;
- `facebook/sapiens2-seg-1b`;
- `facebook/sapiens2-normal-1b`;
- `facebook/sapiens2-pointmap-1b`;
- `facebook/sapiens2-matting-1b`.

The asset manager uses the normal Hugging Face cache/download stack, verifies filenames and revisions, reports expected and actual disk use, and never embeds private historical checkpoint paths. Interrupted downloads remain resumable through Hugging Face.

Identity anchoring uses `sapiens2:pretrain:1b`. It precomputes reference embeddings into a fingerprinted, atomic cache. It supports a shared reference directory or per-backend reference/cache maps, nearest-reference and centroid comparison, start/end steps, cadence, weight, TAE or VAE decode, and a bounded reference-image count.

The Krea2 preset enables nearest-reference similarity, TAE decode, weight `0.05`, cadence `10`, and `keep_loaded=false`. Missing references or stale embeddings fail preflight before training.

## Five-Task Dense Anchors

The dense-anchor target tasks are pose, segmentation, normal, pointmap, and matting, all using 1B checkpoints. Target generation is an explicit preflight/cache job rather than hidden work inside the first optimizer step.

Target caches are keyed by source sample identity, crop/resize metadata, task, checkpoint repository and revision, preprocessing version, output size, and relevant target parameters. Writes use same-filesystem temporary files followed by atomic replacement. Distributed runs let rank zero build and verify targets before other ranks proceed.

Training preserves the validated historical behavior:

1. estimate predicted clean latents from the model output;
2. decode predicted x0 through the configured TAE or VAE path;
3. run the scheduled frozen Sapiens2 task head with gradients retained only to the decoded input;
4. compare its prediction to the cached dataset target using the task-specific loss and mask;
5. add the weighted auxiliary loss and release transient state.

The Krea2 preset enables all five tasks with a shared 1B size and an eight-step dense cadence. One task runs at each dense event in deterministic round-robin order, so each task runs every 40 steps. At most one Sapiens2 teacher is active per training step. Identity and dense scheduling must not load two Sapiens models concurrently.

Identity and dense events share a deterministic auxiliary-work queue. When both become due on the same step, identity runs first and the dense event remains pending for the next step; no event is discarded or executed twice. CRADIO REPA is independent of this Sapiens-only queue.

The lifecycle manager loads or offloads one Sapiens model at a time, uses BF16 frozen weights where supported, bounds previews, and records model-load, decode, forward, loss, and offload timings. The first implementation must not substitute an unvalidated lightweight prediction head.

Public dense configuration adds or restores:

- `sapiens2_model_size`, default `1b`;
- `sapiens2_dense_anchor_enabled`;
- `sapiens2_dense_anchor_tasks`;
- shared and per-task loss weights;
- start step and eight-step default cadence in the Krea2 preset;
- target cache directory and strict missing-target behavior;
- predicted-x0 toggle, TAE/VAE decode policy, preview interval/count, and lifecycle controls.

## Bounded Hugging Face Streaming

Upstream's current streaming backend cannot provide deterministic file listing or aspect buckets. The rebuilt backend adds a bounded, deterministic working-set manifest rather than scanning or downloading the entire dataset.

Configuration covers dataset repository, configuration/subset, split, revision, image/video and caption/fallback columns, filter settings, accepted-sample limit, seed, manifest/cache location, rebuild, and bounded in-memory sample cache. Authentication uses the existing HF environment and never stores a token in dataset JSON.

Rank zero streams until the configured number of accepted records is reached. Each manifest record contains a stable accepted index and source ordinal, JSON-safe metadata, caption lookup data, and verified media dimensions. The manifest header fingerprints every selection-affecting field. It is written atomically with restrictive permissions; other ranks wait and verify the same fingerprint.

The bounded selected working set is materialized only as needed for random access and VAE/text cache preparation. It does not download the complete remote split. An explicit eviction policy may remove source media only after required derived caches are verified.

Aspect buckets, filtering, caption lookup, VAE/text caching, validation selection, and exact resume use the manifest. Resume rejects a changed manifest unless the user explicitly requests a rebuild; topology or dataset changes are not treated as compatible automatically.

The Dataset WebUI gains controls for every new dataloader option and a connection/preflight view showing estimated examples, manifest status, dimensions, cache size, and revision.

## W&B Diagnostics and Artifacts

Add a tracker-oriented diagnostics component rather than scattering W&B-specific logic through the trainer. It collects loss EMAs, trend and best loss, learning rate, gradient norm/clipping, effective batch, throughput, total and component step timing, allocated/reserved/peak VRAM, cache statistics, regularizer metrics, and checkpoint events.

Existing validation media remains canonical and uses consistent global-step keys. Rich metrics are enabled when `report_to` includes W&B and may be disabled independently.

Config, runtime-log, and checkpoint artifacts use a bounded asynchronous queue. Config and final runtime log artifacts are available independently of checkpoint artifacts. Checkpoint upload is opt-in. The queue reports pending, succeeded, and failed uploads and flushes during orderly shutdown within a configurable timeout.

`wandb_delete_local_checkpoints` is an advanced, off-by-default option. Deletion is allowed only after the artifact handle reports a successful completed upload, the target resolves beneath the configured output directory, and checkpoint path/name validation passes. Upload failure never deletes local data.

Offline runs show the exact local `wandb sync` command and run directory in the private UI without emitting an absolute local path into public metadata.

## sFAD Caption Dropout

sFAD builds deterministic token/co-occurrence statistics for local captions and bounded HF manifests. It supports configured protected tokens and multi-word trigger phrases. Protection is case-insensitive and uses longest-match phrase handling. If dropout removes all other content, the protected trigger remains.

Because training normally unloads text encoders, sFAD precomputes a configurable number of text-embedding variants. Variant selection is deterministic from sample ID, global step, and seed. Cache fingerprints include source captions, trigger configuration, statistics, tokenizer/encoder identity, and all probability/schedule parameters.

Retain the historical sigmoid frequency shaping and warmup controls: `p_min`, `p_max`, `alpha`, `center`, `warmup_steps`, `full_strength_steps`, `beta`, variant count, and seed. Log effective strength, dropped tokens, protected triggers, output length, and variant distribution.

## LoRA Weight Noise

Weight noise applies after a successful optimizer step only to named trainable adapter parameters. It must never alter frozen base-model parameters, optimizer state, or unrelated trainable sidecars unless explicitly included.

Support relative RMS-scaled and absolute Gaussian modes, sigma, start/end steps, cadence, include and exclude module patterns, and log cadence. Rank-consistent noise is derived from the global seed, global step, and canonical parameter name so replicated parameters and resumed runs remain reproducible.

The globally disabled path performs no parameter enumeration. The Krea2 preset exposes but does not enable weight noise. Enabling it defaults to relative mode with `sigma=0.0125`.

## Failure Handling and Observability

Enabled experimental features never fail open. Missing assets, stale caches, unsupported model hooks, wrong Sapiens size, incompatible CRADIO adaptor, invalid target shapes, and allocation failures produce actionable preflight errors and Projects status.

Long asset and cache operations report the active model/task and a heartbeat at least every 30 seconds. Completed records survive interruption and are verified before reuse. No fallback silently changes model size, task set, loss, or device policy.

Each auxiliary component logs its loss, current weight, forward time, cache hit rate, peak allocated/reserved VRAM, and skip/error reason. Secrets, captions, and private paths are excluded from public tracker metadata.

## Verification and Acceptance

Use `unittest`, with network and accelerator suites separately marked from ordinary CPU tests.

Required coverage includes:

- experimental descriptor registration, state, retirement, and canonical field binding;
- Projects catalog rendering, detail editing, preset preview/application, dirty-state behavior, and privacy;
- CRADIO selector parsing, HF config adaptor injection, preprocessing, non-square output shape, lifecycle reuse, and release;
- Sapiens2 1B inventory/download resolution, identity cache fingerprints, nearest/centroid losses, and lifecycle exclusion;
- all five dense target formats, atomic caches, round-robin scheduling, predicted-x0 gradients, masks, losses, previews, and interruption resume;
- HF manifest determinism, filtering, dimensions, concurrency, rank coordination, random access, cache eviction, validation, and exact resume rejection;
- sFAD protected phrases, deterministic variants, local/HF parity, cache invalidation, and empty-caption fallback;
- rank-consistent relative/absolute weight noise, schedules, filters, resume, and disabled zero-work path;
- W&B metrics, media keys, queue bounds, offline instructions, upload failure, verified deletion guards, and shutdown flush;
- repository preset round-trip and preservation of unrelated active fields.

Frontend field behavior uses Jest where isolated logic is sufficient and Selenium for Alpine reactivity, dirty state, tab navigation, preset confirmation, and live Projects status.

The decisive accelerator acceptance test uses the current NF4 Krea2 PEFT configuration on a 16 GB RTX 5080. A minimum 50-step run must exercise identity and every dense task without CUDA OOM, non-finite loss, missing gradients, or WSL failure. Disabled-feature throughput must remain within 5% of the pre-change baseline. The run records regularizer timings and peak VRAM; no unmeasured performance claim is accepted.

The active Krea2 configuration is backed up before preset merge. A final fresh-clone test installs the maintained dependency profile, imports the preset, performs preflight, starts the server, and executes the focused smoke path without relying on private historical files.

## Documentation and Rollout

Each feature ships experimental and globally disabled. Only the maintained Krea2 preset enables CRADIO REPA, Sapiens2 identity, and all five dense tasks.

Every pull request supplies its option documentation, dataloader documentation when applicable, Projects description, migration/rollback note, benchmark delta, and required translated documents. A feature moves toward stable only after its unit, UI, and accelerator acceptance checks pass.

If upstream later adds equivalent behavior, compare tests and public configuration explicitly. Mark the local descriptor `equivalent`, provide a migration path, then deprecate and retire the fork implementation in later pull requests. Do not keep parallel implementations indefinitely.

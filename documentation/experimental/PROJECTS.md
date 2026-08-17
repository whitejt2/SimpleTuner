# Experimental Projects

The **Projects** tab is the catalog for features maintained by this fork that
intentionally diverge from upstream SimpleTuner. It is not an environment
manager, a dataset workspace, or a second configuration store.

Projects reads the active training configuration and points to the canonical
fields already owned by the Training, Dataset, and Publishing tabs. Configure
links navigate to those fields. The catalog has no save endpoint and never
copies field labels, defaults, validation rules, credentials, paths, or current
values into its registry.

## Readiness

Each card reports a configuration-aware state:

- `disabled`: the feature exists but is not enabled by the active config;
- `ready`: the enabled feature passed its non-mutating preflight checks;
- `needs configuration`: required settings or cached assets are missing;
- `blocked`: the active model family or configuration is incompatible;
- `unavailable`: required code, dependencies, or runtime capabilities are absent.

Preflight is read-only. Opening Projects does not download a model, initialize
CUDA, modify a config, or create a cache.

## Upstream lifecycle

The upstream relationship is separate from readiness:

- `missing`: upstream has no equivalent behavior;
- `partial`: upstream provides useful primitives but not the complete feature;
- `equivalent`: upstream now covers the accepted behavior;
- `deprecated`: use the upstream path for new configurations;
- `retired`: the fork implementation and active controls have been removed.

When upstream appears equivalent, compare configuration contracts and tests
before changing lifecycle state. Provide a migration path, deprecate the fork
path, and remove it in a later reviewed change. Parallel implementations must
not remain indefinitely.

## Catalog

### C-RADIO REPA

C-RADIOv4-H representation alignment for the maintained Krea 2 preset. The
existing CREPA fields remain authoritative; the fork adds the C-RADIO provider
and lifecycle integration in its dedicated feature change.

### Sapiens2 Identity Anchor

Identity preservation using the pinned official `facebook/sapiens2-pretrain-1b`
checkpoint. The project is globally opt-in and reports missing shared or
per-backend reference assets before training. Its canonical controls begin at
`sapiens2_identity_anchor_enabled`; the maintained Krea preset supplies only
public behavioral values and preserves private reference/cache paths. Bounded,
fingerprinted embeddings are written atomically, and the auxiliary loss runs on
optimizer-step cadence with differentiable TAE or VAE decoding.

### Sapiens2 Dense Anchors

Five rotating Sapiens2 1B teachers cover pose, segmentation, normal, pointmap,
and matting. Dense target generation is an explicit preflight/cache operation,
not hidden work in the first optimizer step. See [Sapiens2 1B Anchors](SAPIENS2_ANCHORS.md)
for exact assets, scheduling, memory lifecycle, cache recovery, and metrics.

### Bounded Hugging Face Streaming

A deterministic bounded manifest makes streamed Hugging Face datasets usable
with file discovery, aspect buckets, and training caches without materializing
the entire dataset.

### W&B Diagnostics and Artifacts

Structured training diagnostics, validation media, bounded asynchronous
artifacts, and useful live logs. Checkpoint upload and deletion remain separate,
explicit, off-by-default controls. The Projects detail reads the path-free local
upload journal and shows queued/uploading/succeeded/failed counts, verified
remote commits, retirement outcomes, and the latest redacted error. It never
embeds checkpoint paths or owns a second settings store; Configure links to the
canonical Publishing fields. See [W&B diagnostics and artifacts](../OPTIONS.md#wandb-diagnostics-and-artifacts)
for redaction, offline behavior, crash recovery, shutdown, and deletion gates.

### sFAD Caption Dropout

Deterministic semantic-frequency-aware caption dropout with protected trigger
phrases and fingerprinted text-embedding variants. Configure links to the
canonical Dataset caption controls; Projects stores no raw captions or paths.
The private longest-match preview is never persisted. Dataset-wide statistics
also support bounded Hugging Face streaming manifests, while caption scope
avoids a dataset scan. Variant selection is stable across ranks and exact
resume, and the shared diagnostics pipeline reports bounded sFAD metrics to
W&B and other configured trackers. See [the dataloader guide](../DATALOADER.md#semantic-frequency-aware-caption-dropout-sfad).

### LoRA Weight Noise

Deterministic post-step Gaussian noise applied only to selected trainable PEFT
or LyCORIS adapter parameters. Relative and absolute modes support constant,
linear, and cosine sigma schedules, bounded start/stop steps, and module-name
exclusions. The noise stream is keyed by training seed, completed optimizer
step, and parameter name; on exact resume the saved step is not perturbed a
second time. EMA updates happen before noising, while checkpoints contain the
actual noised training weights. Tracker diagnostics report applied sigma,
noise norm, tensor count, and parameter count. Legacy `weight_noise_*` CLI
flags from the prototype remain aliases for the canonical
`lora_weight_noise_*` controls. The maintained Krea preset exposes the option
but does not enable it automatically. FSDP2 is rejected at configuration time
because DTensor-sharded noise requires a separate distributed implementation.

## Privacy and ownership

Catalog metadata is public-safe and contains no private dataset names, raw
captions, access tokens, machine paths, output directories, or cache locations.
The active configuration remains the sole owner of those values.

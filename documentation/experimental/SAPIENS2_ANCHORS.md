# Sapiens2 1B Anchors

Sapiens2 anchoring adds optional human-structure supervision to image-model PEFT training. This fork maintains two complementary paths:

- the identity anchor compares decoded predicted-clean images with curated reference embeddings from `facebook/sapiens2-pretrain-1b`;
- dense anchors rotate pose, segmentation, surface-normal, pointmap, and matting losses from the five official Sapiens2 1B task models.

Both paths are globally disabled unless explicitly enabled. The maintained Krea2 preset uses C-RADIO REPA, identity anchoring, and all five dense tasks, but it never supplies private reference, dataset, output, token, or cache paths.

## Training behavior

Dense anchoring runs one task every eight completed optimizer steps in this fixed order:

| Rotation index | Task | Official asset | Default task weight |
|---:|---|---|---:|
| 0 | Pose | `facebook/sapiens2-pose-1b` | `0.5` |
| 1 | Segmentation | `facebook/sapiens2-seg-1b` | `1.0` |
| 2 | Normal | `facebook/sapiens2-normal-1b` | `1.0` |
| 3 | Pointmap | `facebook/sapiens2-pointmap-1b` | `0.25` |
| 4 | Matting | `facebook/sapiens2-matting-1b` | `0.25` |

Each task therefore runs every 40 optimizer steps. Gradient-accumulation microsteps and skipped optimizer updates do not advance the schedule. Scheduler state is saved in checkpoints.

Identity has priority when both anchors are due. The dense event remains queued and runs on the next completed optimizer step; it is not dropped or duplicated.

The auxiliary loss estimates predicted x0 from the current noisy latent and model prediction, decodes it differentiably with TAE or the training VAE, and forwards the decoded image through a frozen Sapiens2 teacher. Gradients flow through the teacher input and decoder to the trainable adapter, never into teacher parameters.

## Startup preflight and caches

Before training begins, dense preflight enumerates the actual selected image samples and replays their persisted resize/crop geometry. Random crop positions are therefore identical to the image geometry used for VAE caching.

Enabling dense anchoring automatically uses the versioned `.dense-anchor-v1.pt` VAE-cache namespace. Existing ordinary latent caches remain untouched, while aligned latents are generated once and reused by later dense-anchor runs.

Source images are lazy-loaded one at a time. Only one Sapiens2 task model is resident while targets are built, and it is unloaded before the next task loads. Rank zero produces targets; distributed ranks synchronize and verify the same union manifest.

Target tensors are content-addressed Safetensors with identity, dtype, shape, and checksum metadata. Writes and the readiness marker are atomic and mode `0600`. Cache keys include source content, dataset and transform fingerprints, task, exact repository revision, preprocessing contract, output size, and target parameters. Raw filepaths and backend names are represented only by hashes.

Default locations:

- Hugging Face model snapshots: `~/.cache/huggingface/hub`, or `cache_dir`/`HF_HUB_CACHE`;
- dense targets: `~/.cache/simpletuner/sapiens2_dense`, or `sapiens2_dense_target_cache_dir`;
- identity targets: `~/.cache/simpletuner/sapiens2_identity`, or the configured identity cache path/map.

Model snapshots and quantized diffusion-model weights are independent: Sapiens2 teachers are frozen BF16 assets, while the Krea2 base model may remain NF4 or another supported training precision.

## Interruption and recovery

Preflight is resumable. A restart reuses every complete target and rebuilds only missing, corrupt, or fingerprint-invalid entries. An interrupted temporary file is never treated as a valid target. Training will not enter the optimizer loop until every enabled task has a verified target for every selected sample.

If geometry metadata is missing, a selected image changes dimensions/content, a pinned teacher is unavailable, or a target is non-finite, startup fails with the current task identified. Correct the source/configuration and restart; do not delete the entire cache unless the diagnostic explicitly identifies broad corruption.

## Memory lifecycle on 16 GB GPUs

The maintained Krea2 configuration uses TAE decode and `sapiens2_dense_keep_loaded=false`. Before a dense event, the identity teacher is offloaded. Before an identity event, the dense teacher is unloaded. Dense teacher saved tensors are moved to pinned CPU memory during autograd, and the teacher unload is attached to the decoded-image backward hook so it cannot be released before gradients finish.

Keeping a teacher loaded can reduce reload latency but is not recommended on a 16 GB RTX 5080. The Sapiens2 model size is fixed to 1B; smaller Sapiens2 variants are deliberately rejected rather than silently substituted.

## Metrics

Dense events publish:

- current task, optimizer step, shared/task weights, raw and weighted task loss;
- decode, teacher-load, teacher-forward, loss, and unload time;
- target-cache hit rate and pending unload state;
- peak CUDA allocated and reserved memory;
- shared event due step, deferral lag, identity/dense indicator, and pending queue depth.

Preflight emits task, completed/total targets, rate, ETA, and hit rate every 30 seconds. The Projects tab gives a read-only five-row view of selected tasks, pinned assets, download state, target-cache completion, and readiness without downloading anything.

## Maintained Krea2 defaults

Apply `config/examples/krea2/krea2-peft-cradio-sapiens-v1.json` with `scripts/merge_krea_experimental_preset.py`. The merge is allowlisted, creates an atomic timestamped backup, removes the legacy `crepa_model` alias, and preserves private paths and unrelated training settings.

You must still configure identity references before enabling the identity anchor. Dense anchors use the selected training dataset and require no separate reference directory.

## Troubleshooting

- **Startup appears idle:** target preflight can be substantial on first use. Check the 30-second heartbeat and Projects task table. Subsequent starts should be cache hits.
- **Download required:** allow Hugging Face access or pre-populate the exact pinned snapshot. Branch names such as `main` are rejected.
- **Missing target at a training step:** the batch filepath/backend identity differs from the preflight manifest. Do not disable strict mode; rebuild metadata and caches.
- **OOM during an auxiliary event:** keep TAE decode, keep both `keep_loaded` controls false, and verify no unrelated process occupies VRAM.
- **Resume cadence differs:** restore the full SimpleTuner checkpoint, not only LoRA weights, because the auxiliary queue is checkpoint state.

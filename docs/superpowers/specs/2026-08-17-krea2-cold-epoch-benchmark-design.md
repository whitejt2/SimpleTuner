# KREA2 1024 Cold-Epoch Benchmark Design

## Goal

Create a clean SimpleTuner environment that measures one complete 1024px KREA2 LoRA epoch from job submission through final artifact creation. The run includes fresh dataset preprocessing, VAE/text caches, Sapiens2 target generation, teacher quantization/loading, validation, checkpointing, and training, while excluding downloads of permanent model assets.

## Preserved inputs

- `/home/simpletuner/.simpletuner/datasets/@k999llyk`, including its 138 images and captions.
- `krea/Krea-2-Raw`, whose cached snapshot contains the transformer, text encoder, tokenizer, scheduler, and VAE.
- `TheDivergentAI/krea2-turbo-distill-lora:krea2_turbo_distill_r128.safetensors` for validation.
- The exact pinned Sapiens2 1B teachers used by the run:
  - `facebook/sapiens2-pretrain-1b`
  - `facebook/sapiens2-seg-1b`
  - `facebook/sapiens2-normal-1b`
  - `facebook/sapiens2-pointmap-1b`
- Source code, Git history, launchers, secrets, authentication, and global SimpleTuner defaults.

The reusable Sapiens2 repositories are relocated from the old output-scoped Hugging Face cache into `/home/simpletuner/.cache/huggingface/hub` before the old output tree is removed. The new benchmark explicitly uses that global cache.

## Deleted state

- The entire old KREA2 output directory, including checkpoints, LoRAs, validation media, manifests, text/VAE caches, Sapiens2 target caches, and runtime state.
- The old `KREA2-PEFT-Experimental` configuration directory.
- Windows-side copied validation images under `E:\SimpleTuner\validation-images`.
- Local W&B run artifacts associated with prior SimpleTuner runs.
- Every cached Hugging Face model repository except the KREA2 Raw repository, Turbo LoRA repository, and the four required Sapiens2 repositories.
- In particular: KREA2 Turbo full model, LTX 2.5, C-RADIO, Qwen2.5-VL, Sapiens2 Pose, and Sapiens2 Matting.

Deletion targets are resolved and checked individually. The dataset, source repository, `.venv`, and permitted model repositories are never recursive deletion roots.

## New environment

The environment is named `KREA2-1024-Cold-Epoch-Benchmark` and writes to `/home/simpletuner/.simpletuner/output/benchmarks/krea2-1024-cold-epoch`.

- Model family: KREA2 Raw LoRA.
- Base precision: NF4 BitsAndBytes, matching the proven fast 16 GiB setup.
- LoRA rank and optimizer: retain the prior known-working rank 64 and Optimi AdamW settings unless a parser invariant requires a canonical equivalent.
- LoRA save format: `comfyui`.
- Schedule: `num_train_epochs=1`, `max_train_steps=0`, batch size 1, and no dataset repeats. With 138 source images and default gradient accumulation 1, the expected epoch is approximately 138 optimizer steps.
- Dataset and validation resolution: 1024x1024.
- W&B: enabled with project `krea2-cold-start-benchmark` and run `krea2-1024-sapiens2-cold-epoch`. If no API credential exists at launch, the server is started with `WANDB_MODE=offline`; the complete local run remains syncable after login rather than failing or prompting during the benchmark.
- Sapiens2 Identity Anchor: enabled with the dataset directory as the identity reference directory and the pinned Pretrain 1B teacher.
- Sapiens2 Dense Anchors: enabled for exactly `seg,normal,pointmap`, using pinned 1B teachers. Pose and Matting are disabled.
- Run-specific identity and dense target caches live beneath the new output directory and start absent.
- Validation: adapter-only Turbo LoRA validation every 100 optimizer steps, 1024x1024, 8 inference steps, guidance 0, fixed seed 42, using the existing positive and negative prompts.
- Checkpointing: every 100 optimizer steps, with a bounded retention limit.

## Timing and acceptance

The authoritative wall-clock benchmark begins immediately before the training job is submitted and ends only when the one-epoch job reaches a successful terminal state and final LoRA/checkpoint artifacts exist. Existing timestamped SimpleTuner logs and W&B provide phase timings. The initial inventory records disk usage and cached repositories; the terminal inventory records elapsed time, optimizer-step count, validation/checkpoint events, output artifacts, and disk usage.

Before launch, verification must prove:

1. No trainer or checkpoint-inference worker is active.
2. Only the permitted permanent model repositories are cached.
3. The new output directory and every run-specific cache are absent.
4. The old experimental configuration is absent.
5. The new JSON configuration and data backend parse successfully.
6. Resolution is 1024, epochs is 1, max steps is 0, W&B is enabled, LoRA format is ComfyUI, Identity is enabled, dense tasks are exactly Seg/Normal/Pointmap, and Turbo LoRA validation/checkpoint intervals are 100.

The benchmark is not considered complete until the epoch itself has run successfully and its elapsed time is reported.

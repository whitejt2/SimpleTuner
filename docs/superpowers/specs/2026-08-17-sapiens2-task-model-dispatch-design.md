# Sapiens2 Dense Task Model Dispatch Design

## Goal

Load each pinned Sapiens2 1B dense checkpoint with its dedicated Transformers task class so Pointmap, Segmentation, and Normal targets can be generated for the requested Krea2 training run.

## Design

`Sapiens2DenseTeacherManager.load` already owns the pinned `Sapiens2DenseAssetSpec`, including its task. It will pass that task to the default model loader. The default loader will use a closed, explicit mapping from the five supported `DenseTask` values to `Sapiens2ForPoseEstimation`, `Sapiens2ForSemanticSegmentation`, `Sapiens2ForNormalEstimation`, `Sapiens2ForPointmapEstimation`, and `Sapiens2ForImageMatting`.

This avoids `AutoModel`, whose `Sapiens2Config` mapping selects the backbone-only `Sapiens2Model` and therefore discards the task head. Explicit dispatch also preserves the pinned local contract and does not trust arbitrary `architectures` metadata. Unsupported tasks fail before checkpoint loading.

Injected test loaders continue receiving keyword arguments, with `task` added as loader context. Existing loaders accept `**kwargs`; regression coverage will prove each supported task reaches the correct class and the selected task is propagated by the manager.

## Error Handling

An invalid task raises `ValueError` with the unsupported task name. A loaded model whose class is wrong will naturally fail the existing typed output contract, but the explicit mapping prevents that state for the built-in loader.

## Verification and Training

The automated regression must fail against the current `AutoModel` implementation, then pass with explicit dispatch for all five tasks. Focused and repository test suites follow. A real preflight will generate or validate Pointmap, Segmentation, and Normal targets from the pinned 1B checkpoints. After promotion and server restart, the existing `krea2.peft-lora-compile` configuration will run at 512 resolution for exactly 1,000 optimizer steps with Sapiens2 identity plus Pointmap, Segmentation, and Normal enabled. Completion requires a successful terminal job state, step 1,000 in the log, and final checkpoint artifacts.

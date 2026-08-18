# Checkpoint Inference Base Override Design

## Problem

Checkpoint Inference always reloads the training environment's pretrained model. Krea 2 LoRAs are trained against `Krea-2-Raw`, while Krea recommends applying them to `Krea-2-Turbo` for intended inference. The current workspace cannot make that comparison without editing the training environment, which would also make resume configuration unsafe.

## Design

Add optional checkpoint-inference-only overrides for the pretrained model path and model flavour. The Checkpoint Inference modal will expose both values, persist them with its existing UI settings, and send them in the existing `settings` payload. The worker will apply validated, non-empty overrides to its private trainer configuration before constructing `Trainer`; it will never mutate the saved training environment.

The service continues to reject inference while training owns the accelerator. This preserves the single-GPU safety boundary and avoids hot-swapping a 12B base inside a live trainer.

## Validation

Service tests prove the settings survive request orchestration. Worker tests prove the overrides are applied before `Trainer` construction and blank values preserve the training base. JavaScript tests prove the modal serializes and persists the fields. A real checkpoint-176 inference run will load `krea/Krea-2-Turbo` at 1024x1024, 8 steps, guidance 0, and seed 42.

## Scope

This change does not automate trainer stop/resume, alter checkpoint contents, or change ordinary validation. It reuses the existing Checkpoint Inference service rather than adding a second validation subsystem.

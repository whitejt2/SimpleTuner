# Sapiens2 Teacher Input Scale Design

## Goal

Reduce Sapiens2 identity and dense-anchor runtime and activation memory without changing the main training resolution, cached target quality, anchor weights, or cadence.

## Design

Add independent `sapiens2_identity_teacher_input_scale` and `sapiens2_dense_teacher_input_scale` settings. Both default to `1.0`, preserving the official 1024-by-768 Sapiens preprocessing contract. Identity values from `0.125` through `1.0` and dense values from `0.25` through `1.0` scale only the differentiable teacher input. The KREA model, decoded-x0 source, reference feature cache, and dense target cache remain at their existing resolutions.

At runtime, a value of `0.5` makes the teacher process 512-by-384 tensors. Identity features remain compatible because they are spatially pooled before comparison. Dense predictions are resized to the unchanged full-resolution cached targets before loss calculation. Gradients continue through interpolation, the frozen teacher, the differentiable decoder, and predicted x0.

## Boundaries

- Reference identity targets and dense targets always use scale `1.0`; their cache identities do not change.
- Only differentiable training-time teacher calls receive the configured scale.
- Invalid identity scales below `0.125`, dense scales below `0.25`, or either scale above `1.0` fail configuration validation.
- Separate controls allow identity and dense anchors to be tuned independently.
- The KREA2 cold benchmark uses `0.125` for identity and `0.25` for dense anchors. The identity cache remains full-resolution; only the differentiable training-time teacher input is reduced to avoid unified-memory paging on a 16 GB GPU.

## UI and Documentation

Expose both values as advanced numeric loss settings with bounds and help text that states the official default and the quality/speed tradeoff. Register them as experimental Sapiens2 fields and document their CLI names.

## Verification

Tests must first fail for the missing behavior, then prove that scaled preprocessing has the expected spatial shape, retains gradients, leaves target generation at the official size, propagates each setting through its regularizer, rejects invalid scales, and exposes both fields through the UI registry. The corrected cold benchmark must complete one 1024 epoch with the configured independent scales, checkpoint and Turbo validation at step 100, and final ComfyUI weights.

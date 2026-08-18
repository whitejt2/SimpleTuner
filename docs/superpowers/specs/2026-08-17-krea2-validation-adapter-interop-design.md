# KREA2 Validation Adapter Interoperability Design

## Issue boundary

This design addresses issue #13 and the KREA2 portion of issue #11. It is limited to loading and sampling validation adapters; it does not alter training-time LoRA weights.

## Problem

External KREA2 LoRAs use module names and parameter targets that do not always match the live SimpleTuner/PEFT graph. Turbo-distillation adapters also require distilled sampling semantics during their validation run, while the base-model comparison must remain raw.

## Design

- Translate supported external KREA2 root/module names to the live transformer graph.
- Distinguish PEFT module targets from parameter targets and rewrite parameter-wrapper state paths only for loading.
- Remove empty PEFT wrappers after temporary validation adapters are deleted.
- Snapshot adapter target state before loading so temporary adapters restore cleanly.
- Apply KREA2 raw/turbo pipeline flavour only for the active validation-adapter run and restore the prior pipeline configuration afterward.

## Safety

The override is validation-scoped. Base validation remains unchanged, adapter failures remain loud, and training configuration/model weights are not mutated.

## Verification

Tests cover external key translation, parameter targets, adapter cleanup, temporary pipeline flavour, adapter strength, and state restoration.

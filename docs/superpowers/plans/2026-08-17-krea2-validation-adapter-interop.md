# KREA2 Validation Adapter Interoperability Implementation Plan

**Goal:** Make KREA2 Raw checkpoints validate accurately with temporary external or Turbo LoRA adapters.

## Tasks

- [x] Add tested external KREA2 module and parameter-target translation.
- [x] Restore canonical module paths after temporary adapter deletion.
- [x] Snapshot target state before loading temporary adapters.
- [x] Add validation-only Raw/Turbo sampling flavour selection.
- [x] Restore pipeline configuration after every adapter run.
- [x] Run the complete focused regression suite before committing the bounded changes.

Tracking: issues #11 and #13.

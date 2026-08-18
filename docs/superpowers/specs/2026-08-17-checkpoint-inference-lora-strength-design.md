# Checkpoint Inference LoRA Strength Design

## Goal

Add a trained-LoRA strength control to the Checkpoint Inference setup form so users can adjust the influence of a loaded checkpoint without modifying the checkpoint or changing Turbo/assistant adapter strength.

## User experience

- Add `LoRA strength` beside the existing Seed, Steps, and CFG generation controls.
- Provide synchronized range and numeric inputs.
- Accept values from `-5.0` through `5.0`, in `0.05` increments, with a default of `1.0`.
- Treat strength as a generation setting. It applies uniformly to every checkpoint selected for the current batch.
- When a single checkpoint remains loaded, later interactive generations use the value currently shown in the form, allowing strength changes between prompts without reloading the checkpoint.
- Do not persist strength in checkpoint metadata or modify checkpoint files.

## Request and validation contract

The browser includes `lora_strength` in the existing `settings` object for initial and interactive generation requests. Existing clients that omit it retain strength `1.0`.

The checkpoint inference service validates the value before starting or queueing work. It must be numeric, finite, and within `[-5.0, 5.0]`. Invalid values return a clear HTTP 400 error; values are not silently clamped.

## Runtime behavior

For each prompt, the inference runtime passes the resolved `lora_strength` to `Validation.validate_prompt(adapter_strength=...)`. The existing validation implementation scales the trained/default PEFT adapter and deliberately skips the assistant adapter name, so the configured Turbo adapter remains at its independently configured strength.

The runtime restores the validation baseline after each prompt using the existing `validate_prompt` lifecycle. Output sidecar metadata records the effective `lora_strength` under `settings` for reproducibility.

## Error handling

- Missing strength: use `1.0`.
- Empty browser input: emit `1.0` rather than omitting or producing `NaN`.
- Non-numeric, non-finite, or out-of-range API input: reject with HTTP 400.
- Runtime conversion remains defensive and raises a clear error if an invalid payload bypasses the service.

## Testing

- JavaScript tests verify default serialization, negative values, and interactive updates.
- Service tests verify defaulting and rejection of non-finite or out-of-range values.
- Worker tests verify the setting is forwarded to `validate_prompt`, applies to every selected checkpoint through shared settings, can change between keep-loaded prompts, and is written to metadata.
- Existing validation adapter tests continue proving trained/default strength does not alter Turbo/assistant strength.

## Follow-up

Track per-checkpoint strength values for mixed-strength batch inference as a separate GitHub issue. That future feature would introduce a checkpoint-name-to-strength map without changing this global generation control.

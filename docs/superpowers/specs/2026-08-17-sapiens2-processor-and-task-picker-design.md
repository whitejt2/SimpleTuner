# Sapiens2 Processor Compatibility and Task Picker Design

## Goal

Keep every maintained Sapiens2 1B teacher compatible with current stable
Transformers and make dense-task selection usable without Ctrl/Shift gestures.

## Processor compatibility

`Sapiens2DensePreprocessSpec.from_processor` will accept processor sizes exposed
either as mappings or as attribute-based `SizeDict` objects. All other pinned
contract checks remain strict: dimensions, normalization, resize/rescale flags,
padding mode, and interpolation must still match. Tests will cover the real
identity, pose, segmentation, normal, pointmap, and matting processor metadata.

## Dense-task control

Only `sapiens2_dense_anchor_tasks` will render as five always-visible checkbox
choices: Pose, Segmentation, Normal, Pointmap, and Matting. Each choice can be
toggled independently. DOM order remains the canonical task order, so form
submission continues producing the existing repeated-field/list representation.
No parser, saved-config, preset, API, or CLI schema changes are required.

## Error handling and compatibility

At least one task remains required by the existing configuration validation.
Older saved arrays load into the corresponding checked choices, and unchecked
choices are omitted using the existing multi-value form behavior. Other generic
multi-select fields retain their current rendering.

## Verification

- Regression test for Transformers `SizeDict` processor metadata.
- Contract checks using all six pinned Sapiens2 1B processors.
- Template tests for independent, non-adjacent checkbox selection and serialized
  task order.
- Existing dense-anchor, field-registry, form, and browser suites.

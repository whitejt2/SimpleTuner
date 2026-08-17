# Sapiens2 Processor and Task Picker Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Support current Transformers `SizeDict` metadata for every Sapiens2 1B teacher and replace the dense-task Ctrl/Shift multi-select with independent checkboxes.

**Architecture:** Preserve the existing processor contracts and `MULTI_SELECT` configuration type. Add only an attribute-size compatibility path and a reusable `checkbox_group` rendering component selected by field metadata, leaving parser and serialized list behavior unchanged.

**Tech Stack:** Python 3.13, Transformers 5.15, Jinja2, HTMX, Bootstrap, unittest, Jest/jsdom.

---

### Task 1: Dense processor `SizeDict` compatibility

**Files:**
- Modify: `simpletuner/helpers/training/dense_anchors.py:386-405`
- Test: `tests/test_dense_anchors.py:541-575`

- [ ] **Step 1: Add the failing regression test**

```python
def test_processor_contract_accepts_transformers_size_dict_attributes(self):
    processor = self._processor("normal")
    processor.size = SimpleNamespace(height=1024, width=768)
    spec = Sapiens2DensePreprocessSpec.from_processor(DenseTask.NORMAL, processor)
    self.assertEqual((1024, 768), spec.size)
    self.assertTrue(spec.do_pad)
```

- [ ] **Step 2: Verify the regression fails**

Run: `.venv/bin/python -m unittest -q tests.test_dense_anchors.DenseTeacherManagerTests.test_processor_contract_accepts_transformers_size_dict_attributes`

Expected: error with `preprocessing metadata does not match its pinned contract`.

- [ ] **Step 3: Accept attribute-based sizes without weakening other checks**

```python
if isinstance(size, Mapping):
    resolved_size = (size.get("height"), size.get("width"))
elif size is not None:
    resolved_size = (getattr(size, "height", None), getattr(size, "width", None))
else:
    resolved_size = None
```

- [ ] **Step 4: Verify unit and real pinned processors**

Run `tests.test_dense_anchors`, then load the pinned identity, pose, segmentation, normal, pointmap, and matting processors and pass them to their respective contract constructors.

Expected: all unit tests pass and all six contracts report `(1024, 768)` with the expected padding modes.

- [ ] **Step 5: Commit**

```bash
git add simpletuner/helpers/training/dense_anchors.py tests/test_dense_anchors.py
git commit -m "fix: accept Transformers SizeDict for dense anchors"
```

### Task 2: Independent dense-task checkboxes

**Files:**
- Modify: `simpletuner/simpletuner_sdk/server/services/field_registry/sections/loss.py:387-400`
- Modify: `simpletuner/templates/partials/form_field_htmx.html:1-890`
- Test: `tests/test_template_rendering.py`
- Test: `tests/test_config_field_validation.py`

- [ ] **Step 1: Add failing registry and template tests**

```python
def test_dense_anchor_tasks_uses_checkbox_group_component(self):
    field = FieldRegistry().get_field("sapiens2_dense_anchor_tasks")
    self.assertEqual("checkbox_group", field.custom_component)

def test_checkbox_group_renders_independent_selected_tasks(self):
    rendered = self.render_field_htmx({
        "id": "sapiens2_dense_anchor_tasks",
        "name": "--sapiens2_dense_anchor_tasks",
        "type": "multi_select",
        "label": "Dense Anchor Tasks",
        "value": ["pose", "pointmap"],
        "options": [
            {"value": "pose", "label": "Pose"},
            {"value": "seg", "label": "Segmentation"},
            {"value": "normal", "label": "Normal"},
            {"value": "pointmap", "label": "Pointmap"},
            {"value": "matting", "label": "Matting"},
        ],
        "custom_component": "checkbox_group",
    })
    self.assertNotIn("<select", rendered)
    self.assertEqual(5, rendered.count('type="checkbox"'))
    self.assertRegex(rendered, r'value="pose"[^>]*checked')
    self.assertRegex(rendered, r'value="pointmap"[^>]*checked')
```

- [ ] **Step 2: Verify both tests fail**

Run the two named tests. Expected: registry component is `None`, and template still renders a `<select multiple>`.

- [ ] **Step 3: Mark the field for checkbox-group rendering**

Add `custom_component="checkbox_group"` to the existing `ConfigField` while keeping `FieldType.MULTI_SELECT`.

- [ ] **Step 4: Render checkbox choices**

Add a `custom_component == 'checkbox_group'` branch before the generic field-type branches. Render one Bootstrap `.form-check-input` checkbox per option with the same field name, unique IDs, canonical option order, checked state from `field_value`, and HTMX validation including all same-name choices.

- [ ] **Step 5: Verify form compatibility**

Run template, field-registry, configuration-field, and parser tests. Expected: non-adjacent checked values serialize as the same ordered repeated field/list used by the existing multi-select.

- [ ] **Step 6: Commit**

```bash
git add simpletuner/simpletuner_sdk/server/services/field_registry/sections/loss.py simpletuner/templates/partials/form_field_htmx.html tests/test_template_rendering.py tests/test_config_field_validation.py
git commit -m "feat: render Sapiens2 dense tasks as checkboxes"
```

### Task 3: Acceptance and integration

**Files:**
- Verify: all changed files

- [ ] **Step 1: Run focused Python and browser tests**

Run dense-anchor, Sapiens2, template-rendering, registry, parser, and relevant Jest suites. Expected: zero failures.

- [ ] **Step 2: Run full Python and browser acceptance**

Run `python -m unittest discover -s tests -t . -q` and Jest in-band. Expected: zero failures beyond documented skips.

- [ ] **Step 3: Review and integrate**

Request code review, address Critical/Important findings, fast-forward `main`, promote it to `/home/simpletuner/SimpleTuner`, restart the server, and verify `/web/` returns HTTP 200.

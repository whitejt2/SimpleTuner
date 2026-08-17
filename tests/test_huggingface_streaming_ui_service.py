import json
import tempfile
import unittest
from pathlib import Path

from simpletuner.helpers.data_backend.huggingface_manifest import (
    StreamingManifestBuilder,
    StreamingManifestSpec,
)
from simpletuner.simpletuner_sdk.server.services.dataset_service import (
    inspect_huggingface_streaming_project,
    project_huggingface_streaming_manifest,
)
from simpletuner.simpletuner_sdk.server.routes.datasets import _streaming_manifest_validations


class _FakeRows:
    def __init__(self, rows):
        self.rows = rows

    def shuffle(self, **_kwargs):
        return self

    def __iter__(self):
        yield from self.rows


class HuggingfaceStreamingUiServiceTests(unittest.TestCase):
    def streaming_dataset(self, directory, **overrides):
        values = {
            "id": "streaming-images",
            "type": "huggingface",
            "dataset_type": "image",
            "dataset_name": "example/images",
            "dataset_config_name": "large",
            "split": "train",
            "revision": "0123456789abcdef",
            "image_column": "image",
            "huggingface": {
                "streaming": True,
                "streaming_seed": 17,
                "streaming_manifest_path": str(Path(directory) / "manifest.json"),
                "streaming_manifest_sample_limit": 2,
                "streaming_manifest_refresh": "if-stale",
            },
        }
        values.update(overrides)
        return values

    def test_projection_requires_a_finite_bound_or_explicit_reuse_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            dataset = self.streaming_dataset(directory)
            dataset["huggingface"].pop("streaming_manifest_sample_limit")

            projection = project_huggingface_streaming_manifest(dataset)

        self.assertEqual(projection["status"], "configuration_required")
        self.assertFalse(projection["configuration_valid"])
        self.assertIn("sample or time bound", projection["message"])

    def test_dataset_route_validation_rejects_unbounded_streaming_before_save(self):
        with tempfile.TemporaryDirectory() as directory:
            dataset = self.streaming_dataset(directory)
            dataset["huggingface"].pop("streaming_manifest_sample_limit")

            messages = _streaming_manifest_validations([dataset])

        self.assertEqual(len(messages), 1)
        self.assertEqual(messages[0].level, "error")
        self.assertEqual(messages[0].field, "streaming-images.streaming_manifest_sample_limit")

    def test_projection_reports_ready_manifest_only_for_exact_dataset_identity(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as directory:
            dataset = self.streaming_dataset(directory)
            manifest_path = Path(directory) / "manifest.json"
            spec = StreamingManifestSpec(
                dataset_name="example/images",
                dataset_config_name="large",
                split="train",
                revision="0123456789abcdef",
                seed=17,
                sample_limit=2,
                time_limit_seconds=None,
                image_column="image",
            )
            StreamingManifestBuilder(
                spec,
                lambda _spec: _FakeRows(
                    [
                        {"id": "one", "image": Image.new("RGB", (64, 32))},
                        {"id": "two", "image": Image.new("RGB", (32, 64))},
                    ]
                ),
            ).build(manifest_path)

            ready = project_huggingface_streaming_manifest(dataset)
            dataset["revision"] = "changed"
            stale = project_huggingface_streaming_manifest(dataset)

        self.assertEqual(ready["status"], "ready")
        self.assertEqual(ready["entry_count"], 2)
        self.assertEqual(ready["cache_state"], "ready")
        self.assertEqual(stale["status"], "stale")
        self.assertFalse(stale["identity_matches"])

    def test_project_inspection_reads_dataset_plan_without_exposing_tokens(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = self.streaming_dataset(directory, auth_token="hf_private_marker")
            plan = root / "datasets.json"
            plan.write_text(json.dumps([dataset]), encoding="utf-8")

            state = inspect_huggingface_streaming_project({"data_backend_config": str(plan)})

        self.assertTrue(state["enabled"])
        self.assertEqual(len(state["datasets"]), 1)
        self.assertNotIn("hf_private_marker", json.dumps(state))

    def test_storage_templates_expose_streaming_only_controls_and_status(self):
        root = Path(__file__).resolve().parents[1]
        for relative in (
            "simpletuner/templates/components/dataloader/sections/storage.html",
            "simpletuner/templates/components/dataloader/sections/storage_body.html",
        ):
            rendered = (root / relative).read_text(encoding="utf-8")
            self.assertIn("streaming_manifest_sample_limit", rendered)
            self.assertIn("streaming_manifest_time_limit_seconds", rendered)
            self.assertIn("streaming_manifest_refresh", rendered)
            self.assertIn("streaming_manifest_path", rendered)
            self.assertIn("_connectionDetails.streaming_manifest", rendered)
            self.assertRegex(rendered, r'x-show="[^"]*\.streaming')


if __name__ == "__main__":
    unittest.main()

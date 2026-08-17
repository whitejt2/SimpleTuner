"""Contract tests for the fork-owned experimental feature registry."""

import dataclasses
import unittest

from simpletuner.simpletuner_sdk.server.services.experimental_registry import (
    ExperimentalFeature,
    ExperimentalRegistry,
    FeatureReadiness,
    UpstreamLifecycle,
)
from simpletuner.simpletuner_sdk.server.services.field_registry.registry import FieldRegistry


class ExperimentalRegistryTests(unittest.TestCase):
    def setUp(self):
        self.field_registry = FieldRegistry()
        self.registry = ExperimentalRegistry(field_registry=self.field_registry)

    def test_default_features_have_unique_slugs_and_stable_order(self):
        features = self.registry.list_features()

        self.assertEqual(
            [feature.slug for feature in features],
            [
                "cradio-repa",
                "sapiens2-identity",
                "sapiens2-dense-anchors",
                "hf-streaming-manifest",
                "wandb-diagnostics",
                "sfad-caption-dropout",
                "lora-weight-noise",
            ],
        )
        self.assertEqual(len(features), len({feature.slug for feature in features}))

    def test_duplicate_slugs_are_rejected(self):
        feature = self.registry.get("cradio-repa")

        with self.assertRaisesRegex(ValueError, "duplicate experimental feature slug"):
            ExperimentalRegistry(features=[feature, feature], field_registry=self.field_registry)

    def test_lifecycle_and_readiness_values_are_stable_public_contracts(self):
        self.assertEqual(
            [item.value for item in UpstreamLifecycle],
            ["missing", "partial", "equivalent", "deprecated", "retired"],
        )
        self.assertEqual(
            [item.value for item in FeatureReadiness],
            ["ready", "disabled", "needs_configuration", "blocked", "unavailable"],
        )
        self.assertTrue(all(isinstance(feature.lifecycle, UpstreamLifecycle) for feature in self.registry.list_features()))

    def test_every_declared_field_resolves_through_canonical_field_registry(self):
        declared_fields = []
        for feature in self.registry.list_features():
            for field_name in feature.field_names:
                declared_fields.append(field_name)
                with self.subTest(feature=feature.slug, field=field_name):
                    self.assertIsNotNone(self.field_registry.get_field(field_name))

        self.assertIn("crepa_enabled", declared_fields)
        self.assertIn("report_to", declared_fields)

    def test_entries_expose_capabilities_documentation_issues_and_edit_targets(self):
        for feature in self.registry.list_features():
            with self.subTest(feature=feature.slug):
                self.assertTrue(feature.required_capabilities)
                self.assertTrue(
                    feature.documentation_url.startswith(
                        "https://github.com/whitejt2/SimpleTuner/blob/main/documentation/experimental/PROJECTS.md#"
                    )
                )
                self.assertRegex(feature.issue_url, r"^https://github\.com/whitejt2/SimpleTuner/issues/\d+$")
                self.assertIn(feature.canonical_tab, {"model", "training", "datasets", "publishing"})
                self.assertTrue(feature.canonical_anchor.startswith("#"))

    def test_registry_metadata_contains_no_embedded_configuration_values(self):
        forbidden_names = {"config", "configuration", "default", "default_value", "value", "values"}

        self.assertTrue(dataclasses.is_dataclass(ExperimentalFeature))
        self.assertFalse(forbidden_names.intersection(field.name for field in dataclasses.fields(ExperimentalFeature)))
        for feature in self.registry.list_features():
            payload = dataclasses.asdict(feature)
            self.assertFalse(forbidden_names.intersection(payload))

    def test_cradio_entry_remains_fork_owned_and_declares_loader_dependencies(self):
        feature = self.registry.get("cradio-repa")

        self.assertEqual(feature.lifecycle, UpstreamLifecycle.PARTIAL)
        self.assertEqual(feature.supported_model_families, ("krea2",))
        self.assertIn("transformers", feature.required_dependencies)
        self.assertIn("huggingface-hub", feature.required_dependencies)

    def test_sapiens2_identity_entry_exposes_canonical_fields_and_exact_loader_dependencies(self):
        feature = self.registry.get("sapiens2-identity")

        self.assertEqual(UpstreamLifecycle.PARTIAL, feature.lifecycle)
        self.assertEqual("sapiens2_identity_anchor_enabled", feature.enable_field)
        self.assertEqual("sapiens2_identity_anchor_enabled", feature.field_names[0])
        self.assertIn("sapiens2_identity_repo", feature.field_names)
        self.assertIn("sapiens2_identity_reference_dir", feature.field_names)
        self.assertIn("transformers", feature.required_dependencies)
        self.assertIn("huggingface-hub", feature.required_dependencies)

    def test_sapiens2_dense_entry_exposes_all_tasks_and_canonical_configuration(self):
        feature = self.registry.get("sapiens2-dense-anchors")

        self.assertEqual(UpstreamLifecycle.PARTIAL, feature.lifecycle)
        self.assertEqual("sapiens2_dense_anchor_enabled", feature.enable_field)
        self.assertEqual("sapiens2_dense_anchor_enabled", feature.field_names[0])
        self.assertIn("sapiens2_dense_anchor_tasks", feature.field_names)
        for task in ("pose", "seg", "normal", "pointmap", "matting"):
            self.assertIn(f"sapiens2_dense_{task}_repo", feature.field_names)
            self.assertIn(f"sapiens2_dense_{task}_revision", feature.field_names)
            self.assertIn(f"sapiens2_dense_{task}_weight", feature.field_names)
        self.assertIn("transformers", feature.required_dependencies)
        self.assertIn("safetensors", feature.required_dependencies)

    def test_wandb_entry_exposes_canonical_diagnostics_and_artifact_fields(self):
        feature = self.registry.get("wandb-diagnostics")

        self.assertEqual("report_to", feature.enable_field)
        for field_name in (
            "wandb_failure_policy",
            "wandb_artifact_upload_config",
            "wandb_artifact_upload_logs",
            "wandb_artifact_max_log_bytes",
            "wandb_artifact_upload_checkpoints",
            "wandb_artifact_queue_size",
            "wandb_artifact_retries",
            "wandb_artifact_retry_delay_seconds",
            "wandb_artifact_delete_local_after_upload",
            "wandb_artifact_minimum_local_checkpoints",
        ):
            self.assertIn(field_name, feature.field_names)
            self.assertIsNotNone(self.field_registry.get_field(field_name))

    def test_sfad_entry_exposes_canonical_disabled_fields_and_dataset_navigation(self):
        feature = self.registry.get("sfad-caption-dropout")

        self.assertEqual(feature.enable_field, "sfad_caption_dropout_enabled")
        self.assertEqual(feature.canonical_tab, "datasets")
        for field_name in (
            "sfad_caption_dropout_enabled",
            "sfad_protected_phrases",
            "sfad_p_min",
            "sfad_p_max",
            "sfad_statistics_scope",
            "sfad_variant_count",
            "sfad_seed",
        ):
            self.assertIn(field_name, feature.field_names)
            field = self.field_registry.get_field(field_name)
            self.assertIsNotNone(field)
        self.assertFalse(self.field_registry.get_field("sfad_caption_dropout_enabled").default_value)


if __name__ == "__main__":
    unittest.main()
